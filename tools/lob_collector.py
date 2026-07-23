"""
LOB collector — standalone LOB recorder for BTC/ETH/SOL across Hyperliquid,
Binance USDⓈ-M futures, and MEXC USDⓈ-M futures.

Designed to run on a *separate* machine to offload data collection from the main
PC (which is busy with the Lab + sidecar). Writes the same CSV format the live
worker uses, so the files merge cleanly when transferred back into the main
`services/inference/recordings/` directory.

----------------------------------------------------------------------------
Why this is its own file (not the sidecar's live.py):

  - No Python deps beyond `websockets` (no torch, numpy, pandas).
  - No engine/sidecar dependency — talks directly to the three venues' public
    WebSockets.
  - One file, ~250 lines, copy-and-run anywhere with Python 3.10+.

----------------------------------------------------------------------------
Run:

    pip install websockets
    python lob_collector.py

Optional env vars:
    OUT_DIR     output directory (default ./recordings)
    BASES       comma list of bases (default BTC,ETH,SOL)
    HOST_TAG    suffix on filenames so two machines' outputs don't collide
                when merged (default empty — same names as the live worker)

----------------------------------------------------------------------------
Output (per pair, per UTC day):

  LOB CSV — primary, 100ms cadence, thesis-compatible:
    timestamp, event_ts, last_update_id, snapshot_ok, mid, spread,
    bid_px_1..20, bid_sz_1..20, ask_px_1..20, ask_sz_1..20,
    funding_rate, open_interest, mark_price   ← aux signals, forward-filled

  Trade tape CSV — one row per trade:
    timestamp, event_ts, px, sz, side

Files:
    {venue}_{symbol}_{YYYYMMDD}[_{HOST}].csv          ← LOB + aux
    {venue}_{symbol}_trades_{YYYYMMDD}[_{HOST}].csv   ← trade tape

  e.g. binance_BTCUSDPERP_20260526.csv
       binance_BTCUSDPERP_trades_20260526.csv
       hyperliquid_BTCUSDPERP_20260526.csv  (+ trades)
       mexc_BTCUSDPERP_20260526.csv         (+ trades)

The LOB column order is append-only: legacy loaders that only read the original
LOB columns keep working unchanged. The new aux columns are forward-filled —
the latest funding/OI/mark known to the collector rides along with every 100ms
row. Funding/OI update at slower cadences (seconds to minutes); they're empty
strings for the brief window before the first message arrives.

Each venue's WS client reconnects independently; one venue dropping doesn't
stop the others. Binance OI has no native push and is REST-polled every 15s.
A status line every 60s shows LOB rows + trades per pair.

Ctrl-C cleanly closes file handles.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone

try:
    import websockets
except ImportError:
    raise SystemExit("Missing dep: pip install websockets")


# ── Config ───────────────────────────────────────────────────────────────────
OUT_DIR = os.environ.get("OUT_DIR", "./recordings")
BASES = [b.strip().upper() for b in os.environ.get("BASES", "BTC,ETH,SOL").split(",") if b.strip()]
HOST_TAG = os.environ.get("HOST_TAG", "").strip()  # appended to filenames if set

RECORD_LEVELS = 20         # how many bid/ask levels per row (matches live.py)
RECORD_STEP_MS = 100       # snapshot cadence — every 100ms write the latest book
LOG_EVERY_S = 60           # status summary cadence

# MEXC perp contract sizes (base coin per contract). Used to normalize MEXC's
# contract-unit volumes into base-coin units, so MEXC sizes match Binance/HL.
MEXC_CONTRACT_SIZE: dict[str, float] = {
    "BTC_USDT": 0.0001,
    "ETH_USDT": 0.01,
    "SOL_USDT": 0.1,
    # Add more if you extend BASES.
}

# (venue, canonical_symbol) we expect from the three venues.
VENUES = ("binance", "hyperliquid", "mexc")
EXPECTED_PAIRS = [(v, f"{b}-USD-PERP") for v in VENUES for b in BASES]


# ── Shared per-pair state ────────────────────────────────────────────────────
# Updated by venue tasks (one writer per pair); read by the 100ms recorder.
# GIL keeps simple dict reads/writes thread-safe enough here.
_books: dict[tuple[str, str], dict] = {}
# Per-pair auxiliary signals — forward-filled into LOB rows. Funding/OI/mark
# update at slower cadences (seconds to minutes); the latest known value rides
# along with every 100ms LOB row so the recorded file is self-contained.
_funding: dict[tuple[str, str], float] = {}
_oi: dict[tuple[str, str], float] = {}
_mark: dict[tuple[str, str], float] = {}
_rows_last: dict[tuple[str, str], int] = defaultdict(int)
_trades_last: dict[tuple[str, str], int] = defaultdict(int)


def _ts_ms() -> int:
    return int(time.time() * 1000)


def _safe_print(msg: str) -> None:
    print(msg, flush=True)


# ── Per-pair CSV writer (daily rotation, lazy open) ──────────────────────────
_writers: dict[tuple[str, str], tuple[str, object, object]] = {}
_trade_writers: dict[tuple[str, str], tuple[str, object, object]] = {}


# Separate per-pair trade tape file: one row per trade, light schema.
def _trade_writer_for(venue: str, symbol: str):
    key = (venue, symbol)
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    cur = _trade_writers.get(key)
    if cur and cur[0] == date:
        return cur[2]
    if cur:
        try:
            cur[1].close()
        except OSError:
            pass
    os.makedirs(OUT_DIR, exist_ok=True)
    venue_tag = venue.replace("-", "")
    sym_tag = symbol.replace("-", "")
    suffix = f"_{HOST_TAG}" if HOST_TAG else ""
    path = os.path.join(OUT_DIR, f"{venue_tag}_{sym_tag}_trades_{date}{suffix}.csv")
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    # buffering=1 (line-buffered) — trade rows are sparse, block buffering would
    # leave them stuck for hours.
    f = open(path, "a", newline="", encoding="utf-8", buffering=1)
    w = csv.writer(f)
    if new:
        w.writerow(["timestamp", "event_ts", "px", "sz", "side"])
    _trade_writers[key] = (date, f, w)
    return w


def _write_trade(venue: str, symbol: str, ts: int, px: float, sz: float, side: str) -> None:
    try:
        w = _trade_writer_for(venue, symbol)
        w.writerow([_ts_ms(), int(ts), px, sz, side])
        _trades_last[(venue, symbol)] += 1
    except Exception:
        pass


def _header() -> list[str]:
    cols = ["timestamp", "event_ts", "last_update_id", "snapshot_ok", "mid", "spread"]
    for k in range(1, RECORD_LEVELS + 1): cols.append(f"bid_px_{k}")
    for k in range(1, RECORD_LEVELS + 1): cols.append(f"bid_sz_{k}")
    for k in range(1, RECORD_LEVELS + 1): cols.append(f"ask_px_{k}")
    for k in range(1, RECORD_LEVELS + 1): cols.append(f"ask_sz_{k}")
    # Auxiliary columns — appended so any consumer that only reads the LOB
    # columns (e.g. the thesis loader) keeps working unchanged.
    cols += ["funding_rate", "open_interest", "mark_price"]
    return cols


def _writer_for(venue: str, symbol: str):
    key = (venue, symbol)
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    cur = _writers.get(key)
    if cur and cur[0] == date:
        return cur[2]
    if cur:
        try:
            cur[1].close()
        except OSError:
            pass
    os.makedirs(OUT_DIR, exist_ok=True)
    venue_tag = venue.replace("-", "")
    sym_tag = symbol.replace("-", "")
    suffix = f"_{HOST_TAG}" if HOST_TAG else ""
    path = os.path.join(OUT_DIR, f"{venue_tag}_{sym_tag}_{date}{suffix}.csv")
    expected = _header()
    # If a same-day file exists with a different (older) schema, rotate it aside
    # so we don't write wider rows under a narrower header (CSV corruption).
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with open(path, "r", encoding="utf-8") as rf:
                first = rf.readline().rstrip("\r\n").split(",")
            if first != expected:
                legacy = path.replace(".csv", "_legacy.csv")
                n = 1
                while os.path.exists(legacy):
                    legacy = path.replace(".csv", f"_legacy{n}.csv"); n += 1
                os.rename(path, legacy)
                _safe_print(f"[recorder] schema drift on {os.path.basename(path)} — rotated to {os.path.basename(legacy)}")
        except OSError:
            pass
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(expected)
        f.flush()
    _writers[key] = (date, f, w)
    return w


def _write_row(venue: str, symbol: str, snap: dict | None) -> None:
    w = _writer_for(venue, symbol)
    now = _ts_ms()
    key = (venue, symbol)
    aux = [_funding.get(key, ""), _oi.get(key, ""), _mark.get(key, "")]
    if not snap:
        # Empty row keeps the time grid aligned when a venue is briefly down.
        w.writerow([now, "", "", 0, "", ""] + [""] * (RECORD_LEVELS * 4) + aux)
        return
    bids, asks = snap["bids"], snap["asks"]
    fresh = (now - snap["ts"]) < 2000
    best_bid = bids[0][0] if bids else ""
    best_ask = asks[0][0] if asks else ""
    spread = (best_ask - best_bid) if (bids and asks) else ""
    row = [now, snap["ts"], snap["ts"], 1 if fresh else 0, snap["mid"], spread]
    def px(side, i): return side[i][0] if i < len(side) else ""
    def sz(side, i): return side[i][1] if i < len(side) else ""
    row += [px(bids, k) for k in range(RECORD_LEVELS)]
    row += [sz(bids, k) for k in range(RECORD_LEVELS)]
    row += [px(asks, k) for k in range(RECORD_LEVELS)]
    row += [sz(asks, k) for k in range(RECORD_LEVELS)]
    row += aux
    w.writerow(row)
    _rows_last[key] += 1


# ── Binance USDⓈ-M futures (perp) ────────────────────────────────────────────
async def collect_binance() -> None:
    """Binance USDⓈ-M order book over WS (depth only).

    Mark/funding and the trade tape are NOT taken from WS: binance's WS edge
    delivers depthUpdate to this box but silently drops markPrice/aggTrade
    subscriptions — even on dedicated single-stream sockets (observed
    2026-05-29). It is NOT jurisdiction blocking: every REST endpoint
    (premiumIndex/aggTrades/openInterest) returns 200 with live data from the
    same IP. The most likely cause is anti-scraping throttling of high-volume
    WS streams from datacenter ASNs. So we keep depth on WS (it's healthy) and
    poll the aux feeds over REST — see collect_binance_mark / collect_binance_trades.
    """
    streams_list = [f"{b.lower()}usdt@depth20@100ms" for b in BASES]
    url = f"wss://fstream.binance.com/stream?streams={'/'.join(streams_list)}"
    while True:
        try:
            # Binance responds to protocol-level pings; default config is fine.
            async with websockets.connect(url, max_size=2 ** 22) as ws:
                _safe_print(f"[binance] connected: depth(WS) for {','.join(b + 'USDT' for b in BASES)}"
                            "  (mark/funding/trades via REST)")
                # Depth-liveness watchdog: reconnect if the book stalls >STALL_S.
                STALL_S = 20.0
                conn_t0 = time.time()
                last_depth = time.time()
                async for msg in ws:
                    try:
                        m = json.loads(msg)
                    except (ValueError, TypeError):
                        continue
                    d = m.get("data") or {}
                    e = d.get("e")
                    s = d.get("s", "")
                    if not s.endswith("USDT"):
                        continue
                    base = s[:-4]
                    if base not in BASES:
                        continue
                    key = ("binance", f"{base}-USD-PERP")
                    now = time.time()
                    if e == "depthUpdate":
                        last_depth = now
                    elif now - conn_t0 > STALL_S and now - last_depth > STALL_S:
                        # The order book itself has stalled — genuine dead socket;
                        # drop it so the outer while-loop reconnects fresh.
                        raise RuntimeError(
                            f"depth stalled {now - last_depth:.0f}s — forcing reconnect"
                        )
                    if e == "depthUpdate":
                        bids = [[float(p), float(q)] for p, q in (d.get("b") or [])[:RECORD_LEVELS]]
                        asks = [[float(p), float(q)] for p, q in (d.get("a") or [])[:RECORD_LEVELS]]
                        if not bids or not asks:
                            continue
                        _books[key] = {
                            "bids": bids, "asks": asks,
                            "mid": (bids[0][0] + asks[0][0]) / 2,
                            "ts": int(d.get("T") or d.get("E") or _ts_ms()),
                        }
        except Exception as exc:
            _safe_print(f"[binance] disconnect ({type(exc).__name__}: {exc}) — retrying in 3s")
            await asyncio.sleep(3)


# Mark price + funding via REST (WS markPrice is withheld from datacenter IPs —
# see collect_binance docstring). The no-symbol premiumIndex returns mark +
# funding for every contract in a single call; poll at the WS stream's 1s cadence.
async def collect_binance_mark() -> None:
    import urllib.request, urllib.error
    loop = asyncio.get_event_loop()
    want = {f"{b}USDT": b for b in BASES}

    def _fetch():
        try:
            with urllib.request.urlopen(
                "https://fapi.binance.com/fapi/v1/premiumIndex", timeout=5
            ) as r:
                return json.loads(r.read())
        except Exception:
            # Any fetch error (timeout, IncompleteRead, partial JSON, DNS, ...)
            # must NOT crash the poller — a transient REST hiccup once took the
            # whole collector down via asyncio.gather. Return None; caller retries.
            return None

    while True:
        arr = await loop.run_in_executor(None, _fetch)
        if isinstance(arr, list):
            for item in arr:
                b = want.get(item.get("symbol"))
                if not b:
                    continue
                key = ("binance", f"{b}-USD-PERP")
                mp = item.get("markPrice")
                fr = item.get("lastFundingRate")
                if mp is not None:
                    try:
                        _mark[key] = float(mp)
                    except (TypeError, ValueError):
                        pass
                if fr not in (None, ""):
                    try:
                        _funding[key] = float(fr)
                    except (TypeError, ValueError):
                        pass
        await asyncio.sleep(1)


# Trade tape via REST aggTrades poll (WS aggTrade is withheld — see above).
# Track the last seen aggId per symbol and fetch forward; paginate on bursts so
# we never miss trades between polls.
async def collect_binance_trades() -> None:
    import urllib.request, urllib.error
    loop = asyncio.get_event_loop()
    last_id: dict[str, int] = {}

    def _fetch(sym: str, from_id: int | None):
        q = f"symbol={sym}&limit=1000"
        if from_id is not None:
            q += f"&fromId={from_id}"
        try:
            with urllib.request.urlopen(
                f"https://fapi.binance.com/fapi/v1/aggTrades?{q}", timeout=5
            ) as r:
                return json.loads(r.read())
        except Exception:
            # Any fetch error (timeout, IncompleteRead, partial JSON, DNS, ...)
            # must NOT crash the poller — a transient REST hiccup once took the
            # whole collector down via asyncio.gather. Return None; caller retries.
            return None

    await asyncio.sleep(2)  # let the WS settle first
    while True:
        for b in BASES:
            sym = f"{b}USDT"
            fid = last_id.get(sym)
            arr = await loop.run_in_executor(None, _fetch, sym, (fid + 1) if fid is not None else None)
            if not isinstance(arr, list) or not arr:
                continue
            # First poll: set the watermark, don't backfill pre-start history.
            if fid is None:
                last_id[sym] = max(int(t["a"]) for t in arr)
                continue
            while True:
                for t in arr:
                    aid = int(t["a"])
                    if aid <= last_id[sym]:
                        continue
                    # `m` true = buyer is maker → taker was the seller, side='sell'.
                    side = "sell" if t.get("m") else "buy"
                    _write_trade("binance", f"{b}-USD-PERP",
                                 int(t.get("T") or _ts_ms()),
                                 float(t.get("p")), float(t.get("q")), side)
                    last_id[sym] = aid
                if len(arr) < 1000:
                    break  # caught up
                # Hit the page cap — a burst; pull the next page forward immediately.
                arr = await loop.run_in_executor(None, _fetch, sym, last_id[sym] + 1)
                if not isinstance(arr, list) or not arr:
                    break
        await asyncio.sleep(1)


# Binance USDⓈ-M doesn't push open interest over WS — REST-poll instead.
# 15s cadence matches the engine's adapter and is plenty for OI dynamics.
async def collect_binance_oi() -> None:
    import urllib.request, urllib.error  # stdlib HTTP, keeps deps to `websockets` only
    loop = asyncio.get_event_loop()

    def _fetch(sym: str):
        try:
            with urllib.request.urlopen(
                f"https://fapi.binance.com/fapi/v1/openInterest?symbol={sym}", timeout=5
            ) as r:
                return json.loads(r.read())
        except Exception:
            # Any fetch error (timeout, IncompleteRead, partial JSON, DNS, ...)
            # must NOT crash the poller — a transient REST hiccup once took the
            # whole collector down via asyncio.gather. Return None; caller retries.
            return None

    await asyncio.sleep(2)  # let the WS settle before the first poll
    while True:
        for b in BASES:
            j = await loop.run_in_executor(None, _fetch, f"{b}USDT")
            if j and j.get("openInterest") is not None:
                _oi[("binance", f"{b}-USD-PERP")] = float(j["openInterest"])
        await asyncio.sleep(15)


# ── Hyperliquid ──────────────────────────────────────────────────────────────
async def collect_hl() -> None:
    url = "wss://api.hyperliquid.xyz/ws"
    while True:
        try:
            # HL wants JSON application-level pings; disable protocol pings.
            async with websockets.connect(url, max_size=2 ** 22, ping_interval=None) as ws:
                for b in BASES:
                    await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": b}}))
                    # activeAssetCtx packs funding + openInterest + markPx in one push.
                    await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "activeAssetCtx", "coin": b}}))
                    await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": b}}))

                async def _pinger() -> None:
                    while True:
                        await asyncio.sleep(30)
                        try:
                            await ws.send(json.dumps({"method": "ping"}))
                        except Exception:
                            return

                ping_task = asyncio.create_task(_pinger())
                _safe_print(f"[hyperliquid] connected: {','.join(BASES)} perps")
                try:
                    async for msg in ws:
                        try:
                            m = json.loads(msg)
                        except (ValueError, TypeError):
                            continue
                        ch = m.get("channel")
                        d = m.get("data") or {}
                        if ch == "l2Book":
                            coin = d.get("coin")
                            if not coin or coin not in BASES:
                                continue
                            # levels is [[bidLevels], [askLevels]] — each level is {px,sz,n}.
                            levels = d.get("levels") or [[], []]
                            bids_raw = levels[0] if len(levels) > 0 else []
                            asks_raw = levels[1] if len(levels) > 1 else []
                            bids = [[float(l["px"]), float(l["sz"])] for l in bids_raw[:RECORD_LEVELS]]
                            asks = [[float(l["px"]), float(l["sz"])] for l in asks_raw[:RECORD_LEVELS]]
                            if not bids or not asks:
                                continue
                            _books[("hyperliquid", f"{coin}-USD-PERP")] = {
                                "bids": bids, "asks": asks,
                                "mid": (bids[0][0] + asks[0][0]) / 2,
                                "ts": int(d.get("time") or _ts_ms()),
                            }
                        elif ch == "activeAssetCtx":
                            coin = d.get("coin")
                            ctx = d.get("ctx") or {}
                            if not coin or coin not in BASES:
                                continue
                            key = ("hyperliquid", f"{coin}-USD-PERP")
                            if ctx.get("funding") is not None:
                                _funding[key] = float(ctx["funding"])
                            if ctx.get("openInterest") is not None:
                                _oi[key] = float(ctx["openInterest"])
                            if ctx.get("markPx") is not None:
                                _mark[key] = float(ctx["markPx"])
                        elif ch == "trades":
                            trades = d if isinstance(d, list) else []
                            for t in trades:
                                coin = t.get("coin")
                                if not coin or coin not in BASES:
                                    continue
                                side = "buy" if t.get("side") == "B" else "sell"
                                _write_trade("hyperliquid", f"{coin}-USD-PERP",
                                             int(t.get("time") or _ts_ms()),
                                             float(t.get("px")), float(t.get("sz")), side)
                finally:
                    ping_task.cancel()
        except Exception as exc:
            _safe_print(f"[hyperliquid] disconnect ({type(exc).__name__}: {exc}) — retrying in 3s")
            await asyncio.sleep(3)


# ── MEXC USDⓈ-M futures ──────────────────────────────────────────────────────
async def collect_mexc() -> None:
    url = "wss://contract.mexc.com/edge"
    while True:
        try:
            # MEXC also wants JSON-level pings; disable protocol pings.
            async with websockets.connect(url, max_size=2 ** 22, ping_interval=None) as ws:
                for b in BASES:
                    venue_sym = f"{b}_USDT"
                    await ws.send(json.dumps({"method": "sub.depth.full", "param": {"symbol": venue_sym, "limit": 20}}))
                    # ticker carries fundingRate + holdVol (OI in contracts) + fairPrice (mark).
                    await ws.send(json.dumps({"method": "sub.ticker", "param": {"symbol": venue_sym}}))
                    # `deal` is the trade tape.
                    await ws.send(json.dumps({"method": "sub.deal", "param": {"symbol": venue_sym}}))

                async def _pinger() -> None:
                    while True:
                        await asyncio.sleep(15)
                        try:
                            await ws.send(json.dumps({"method": "ping"}))
                        except Exception:
                            return

                ping_task = asyncio.create_task(_pinger())
                _safe_print(f"[mexc] connected: depth+ticker+deal for {','.join(b + '_USDT' for b in BASES)}")
                try:
                    async for msg in ws:
                        try:
                            m = json.loads(msg)
                        except (ValueError, TypeError):
                            continue
                        ch = m.get("channel")
                        venue_sym = m.get("symbol", "")
                        if not venue_sym.endswith("_USDT"):
                            continue
                        base = venue_sym.split("_")[0]
                        if base not in BASES:
                            continue
                        csize = MEXC_CONTRACT_SIZE.get(venue_sym, 1.0)
                        key = ("mexc", f"{base}-USD-PERP")
                        d = m.get("data") or {}
                        if ch in ("push.depth.full", "push.depth"):
                            bids = [[float(l[0]), float(l[1]) * csize] for l in (d.get("bids") or [])[:RECORD_LEVELS]]
                            asks = [[float(l[0]), float(l[1]) * csize] for l in (d.get("asks") or [])[:RECORD_LEVELS]]
                            if not bids or not asks:
                                continue
                            _books[key] = {
                                "bids": bids, "asks": asks,
                                "mid": (bids[0][0] + asks[0][0]) / 2,
                                "ts": int(m.get("ts") or _ts_ms()),
                            }
                        elif ch == "push.ticker":
                            if d.get("fundingRate") is not None:
                                _funding[key] = float(d["fundingRate"])
                            if d.get("holdVol") is not None:
                                _oi[key] = float(d["holdVol"]) * csize     # contracts → base coin
                            if d.get("fairPrice") is not None:
                                _mark[key] = float(d["fairPrice"])
                            elif d.get("lastPrice") is not None:
                                _mark[key] = float(d["lastPrice"])           # fallback if fairPrice missing
                        elif ch == "push.deal":
                            # MEXC sends push.deal data as an array of trades (sometimes
                            # batched). Accept the legacy single-object form too.
                            trades = d if isinstance(d, list) else [d]
                            for tr in trades:
                                side = "buy" if tr.get("T") == 1 else "sell"
                                _write_trade("mexc", f"{base}-USD-PERP",
                                             int(tr.get("t") or _ts_ms()),
                                             float(tr.get("p")), float(tr.get("v")) * csize, side)
                finally:
                    ping_task.cancel()
        except Exception as exc:
            _safe_print(f"[mexc] disconnect ({type(exc).__name__}: {exc}) — retrying in 3s")
            await asyncio.sleep(3)


# ── Recorder + status ────────────────────────────────────────────────────────
async def recorder() -> None:
    while True:
        await asyncio.sleep(RECORD_STEP_MS / 1000)
        # Write a row for every expected pair so the time grid stays uniform,
        # even when a venue is briefly down (snapshot_ok=0 marks those rows).
        for venue, sym in EXPECTED_PAIRS:
            try:
                _write_row(venue, sym, _books.get((venue, sym)))
            except Exception as exc:
                _safe_print(f"[recorder] write failed {venue}|{sym}: {exc}")


async def status_log() -> None:
    last_total_rows: dict[tuple[str, str], int] = defaultdict(int)
    last_total_trades: dict[tuple[str, str], int] = defaultdict(int)
    while True:
        await asyncio.sleep(LOG_EVERY_S)
        parts = []
        for venue, sym in EXPECTED_PAIRS:
            n = _rows_last[(venue, sym)]
            t = _trades_last[(venue, sym)]
            parts.append(f"{venue.split('-')[0][:4]}:{sym.split('-')[0]} {n}r/{t}t")
            last_total_rows[(venue, sym)] += n
            last_total_trades[(venue, sym)] += t
        total_r = sum(last_total_rows.values())
        total_t = sum(last_total_trades.values())
        _safe_print(
            f"[status] last {LOG_EVERY_S}s: " + " | ".join(parts) +
            f"  (totals: {total_r:,} LOB rows, {total_t:,} trades)"
        )
        for k in list(_rows_last.keys()):
            _rows_last[k] = 0
        for k in list(_trades_last.keys()):
            _trades_last[k] = 0


# ── Entry ────────────────────────────────────────────────────────────────────
async def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    _safe_print(
        f"[collector] out={os.path.abspath(OUT_DIR)} bases={','.join(BASES)} "
        f"host_tag={HOST_TAG or '<none>'}  recording {len(EXPECTED_PAIRS)} pairs"
    )
    try:
        await asyncio.gather(
            collect_binance(),
            collect_binance_oi(),     # OI is REST-only — separate poller
            collect_binance_mark(),   # mark+funding via REST (WS withheld on datacenter IPs)
            collect_binance_trades(), # trade tape via REST aggTrades poll
            collect_hl(),
            collect_mexc(),
            recorder(),
            status_log(),
        )
    finally:
        # Best-effort flush on shutdown.
        for _, f, _ in list(_writers.values()) + list(_trade_writers.values()):
            try:
                f.close()
            except OSError:
                pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _safe_print("\n[collector] stopped")
