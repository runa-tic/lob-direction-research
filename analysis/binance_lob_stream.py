#!/usr/bin/env python3
"""
Stream Binance BTCUSDT order book updates and emit snapshots to CSV.

Default behavior:
- Initialize with REST snapshot (limit=1000).
- Consume diff depth stream at 100ms.
- Emit snapshots every time_step_ms to CSV.

CSV schema (one row per snapshot):
elapsed_ms, snapshot_ts, event_ts, last_update_id, snapshot_ok, mid, spread,
bid_px_1, bid_sz_1, ... bid_px_N, bid_sz_N,
ask_px_1, ask_sz_1, ... ask_px_N, ask_sz_N
Where bid/ask level 1 is best bid/ask.
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from collections import deque
from typing import Deque, Dict, List, Tuple

import aiohttp
import contextlib
import websockets
from websockets.exceptions import ConnectionClosedError

REST_ENDPOINT_TEMPLATE = "https://api.{domain}/api/v3/depth"
WS_ENDPOINT_TEMPLATE = "wss://stream.{domain}:9443/ws"
SNAPSHOT_LIMIT = 1000


def now_ms() -> int:
    return int(time.time() * 1000)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Binance LOB streamer to CSV.")
    p.add_argument("--symbol", default="btcusdt", help="Symbol, e.g., btcusdt")
    p.add_argument(
        "--symbols",
        default=None,
        help="Comma-separated symbols to run concurrently.",
    )
    p.add_argument(
        "--domain",
        default="binance.com",
        help="Binance domain (e.g., binance.com or binance.us).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="REST snapshot depth limit (ignored; always 1000).",
    )
    p.add_argument(
        "--levels",
        type=int,
        default=None,
        help="How many levels per side in each snapshot. If omitted, prompts.",
    )
    p.add_argument(
        "--time-step-ms",
        type=int,
        default=None,
        help="Sampling interval in ms. If omitted, prompts.",
    )
    p.add_argument(
        "--duration-seconds",
        type=int,
        default=None,
        help="How long to run in seconds. If omitted, prompts.",
    )
    p.add_argument(
        "--max-stale-seconds",
        type=int,
        default=60,
        help="Stop if no updates are applied for this many seconds.",
    )
    p.add_argument(
        "--warn-stale-seconds",
        type=float,
        default=3.0,
        help="Warn if no updates/WS messages for this many seconds.",
    )
    p.add_argument(
        "--autoresync-seconds",
        type=float,
        default=4.0,
        help="If ws remains unsynced for this many seconds, force resync.",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path for stdout/stderr.",
    )
    p.add_argument(
        "--output",
        default="auto",
        help="Output CSV file path, or 'auto' for SYMBOL_START_END.csv.",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for CSV/log files.",
    )
    return p.parse_args()


async def fetch_snapshot(
    session: aiohttp.ClientSession, symbol: str, rest_endpoint: str
):
    params = {"symbol": symbol.upper(), "limit": str(SNAPSHOT_LIMIT)}
    async with session.get(rest_endpoint, params=params, timeout=10) as resp:
        resp.raise_for_status()
        data = await resp.json()
    bids = {float(p): float(q) for p, q in data["bids"]}
    asks = {float(p): float(q) for p, q in data["asks"]}
    return data["lastUpdateId"], bids, asks


def apply_depth_updates(
    bids: Dict[float, float],
    asks: Dict[float, float],
    updates: List[Tuple[float, float]],
    side: str,
):
    book = bids if side == "bids" else asks
    for price, qty in updates:
        if qty == 0.0:
            book.pop(price, None)
        else:
            book[price] = qty


def sorted_levels(
    bids: Dict[float, float],
    asks: Dict[float, float],
    levels: int,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    bids_sorted = sorted(bids.items(), key=lambda x: x[0], reverse=True)
    asks_sorted = sorted(asks.items(), key=lambda x: x[0])
    if levels > 0:
        bids_sorted = bids_sorted[:levels]
        asks_sorted = asks_sorted[:levels]
    return bids_sorted, asks_sorted


async def stream_lob():
    args = parse_args()
    if args.log_file:
        log_fh = open(args.log_file, "a", buffering=1)

        class Tee:
            def __init__(self, *files):
                self.files = files

            def write(self, data):
                for f in self.files:
                    f.write(data)

            def flush(self):
                for f in self.files:
                    f.flush()

        sys.stdout = Tee(sys.stdout, log_fh)
        sys.stderr = Tee(sys.stderr, log_fh)

    if args.symbols:
        if args.levels is None or args.duration_seconds is None or args.time_step_ms is None:
            raise ValueError(
                "--levels, --duration-seconds, and --time-step-ms are required with --symbols"
            )
        symbols = [s.strip().lower() for s in args.symbols.split(",") if s.strip()]
        if not symbols:
            raise ValueError("--symbols provided but empty.")
        if args.output not in ("auto", "", None):
            print("[warn] --output ignored in multi-symbol mode; using auto naming.")

        start_dt = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        sym_tag = "".join(s.upper() for s in symbols)
        base_dir = args.out_dir or os.getcwd()
        run_dir = os.path.join(base_dir, f"{start_dt}-RUNNING-{sym_tag}")
        os.makedirs(run_dir, exist_ok=True)

        async def run_child(symbol: str):
            start_dt = time.strftime("%Y%m%d-%H%M%S", time.localtime())
            log_name = f"{symbol.upper()}_{start_dt}.log"
            cmd = [
                sys.executable,
                __file__,
                "--symbol",
                symbol,
                "--domain",
                args.domain,
                "--levels",
                str(args.levels),
                "--duration-seconds",
                str(args.duration_seconds),
                "--time-step-ms",
                str(args.time_step_ms),
                "--max-stale-seconds",
                str(args.max_stale_seconds),
                "--warn-stale-seconds",
                str(args.warn_stale_seconds),
                "--autoresync-seconds",
                str(args.autoresync_seconds),
                "--output",
                "auto",
                "--out-dir",
                run_dir,
                "--log-file",
                os.path.join(run_dir, log_name),
            ]
            proc = await asyncio.create_subprocess_exec(*cmd)
            await proc.wait()

        await asyncio.gather(*(run_child(sym) for sym in symbols))
        end_dt = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        final_dir = os.path.join(base_dir, f"{start_dt}-{end_dt}-{sym_tag}")
        if os.path.exists(final_dir):
            suffix = 1
            while os.path.exists(f"{final_dir}_{suffix}"):
                suffix += 1
            final_dir = f"{final_dir}_{suffix}"
        os.replace(run_dir, final_dir)
        return
    if args.levels is None:
        args.levels = int(input("Enter depth: ").strip())
    if args.duration_seconds is None:
        args.duration_seconds = int(input("Enter time span (seconds): ").strip())
    if args.time_step_ms is None:
        args.time_step_ms = int(input("Enter time step (ms): ").strip())
    if args.levels <= 0:
        raise ValueError("--levels must be > 0.")
    if SNAPSHOT_LIMIT < args.levels:
        raise ValueError("--levels must be <= 1000.")

    symbol = args.symbol.lower()
    rest_endpoint = REST_ENDPOINT_TEMPLATE.format(domain=args.domain)
    ws_endpoint = WS_ENDPOINT_TEMPLATE.format(domain=args.domain)
    ws_url = f"{ws_endpoint}/{symbol}@depth@100ms"

    end_mono = None
    run_started = asyncio.Event()
    startup_deadline = time.monotonic() + args.duration_seconds

    bids: Dict[float, float] = {}
    asks: Dict[float, float] = {}
    last_update_id = 0
    last_event_ts = 0

    snapshot_ready = False
    ws_synced = False
    ws_messages_received = 0
    last_ws_msg_mono = 0.0
    last_applied_mono = 0.0
    unsynced_since_mono = 0.0
    force_reconnect = asyncio.Event()

    buffer: Deque[dict] = deque()
    lock = asyncio.Lock()

    async def ws_consumer_task():
        nonlocal last_update_id, last_event_ts, snapshot_ready, ws_synced
        nonlocal ws_messages_received, last_ws_msg_mono, end_mono
        nonlocal unsynced_since_mono

        async def load_snapshot(session: aiohttp.ClientSession) -> bool:
            nonlocal last_update_id, snapshot_ready, end_mono, ws_synced
            nonlocal unsynced_since_mono
            try:
                last_update_id, new_bids, new_asks = await fetch_snapshot(
                    session, symbol, rest_endpoint
                )
            except Exception as e:
                print(f"[warn] snapshot fetch failed: {e}")
                return False
            async with lock:
                bids.clear()
                bids.update(new_bids)
                asks.clear()
                asks.update(new_asks)
                snapshot_ready = True
                ws_synced = False
                unsynced_since_mono = time.monotonic()
            if not run_started.is_set():
                end_mono = time.monotonic() + args.duration_seconds
                run_started.set()
            return True

        def apply_event(data: dict) -> bool:
            nonlocal last_update_id, last_event_ts, ws_synced, last_applied_mono
            nonlocal unsynced_since_mono
            event_u = data["u"]
            if event_u <= last_update_id:
                return True
            bid_updates = [(float(p), float(q)) for p, q in data["b"]]
            ask_updates = [(float(p), float(q)) for p, q in data["a"]]
            apply_depth_updates(bids, asks, bid_updates, "bids")
            apply_depth_updates(bids, asks, ask_updates, "asks")
            last_update_id = event_u
            last_event_ts = data.get("E", last_event_ts)
            last_applied_mono = time.monotonic()
            ws_synced = True
            unsynced_since_mono = 0.0
            return True

        async def resync(session: aiohttp.ClientSession):
            nonlocal ws_synced, snapshot_ready
            ws_synced = False
            async with lock:
                snapshot_ready = False
                bids.clear()
                asks.clear()
                buffer.clear()
            await asyncio.sleep(0.25)
            await load_snapshot(session)

        try:
            async with aiohttp.ClientSession() as session:
                backoff = 0.5
                while True:
                    if end_mono is not None and time.monotonic() >= end_mono:
                        break
                    try:
                        ws = await websockets.connect(
                            ws_url, ping_interval=20, ping_timeout=20, close_timeout=5
                        )
                    except Exception as e:
                        print(f"[warn] websocket connect failed: {e}")
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2.0, 30.0)
                        continue

                    backoff = 0.5
                    last_ws_msg_mono = 0.0
                    print("[info] websocket connected")
                    async with ws:
                        async def reader():
                            nonlocal ws_messages_received, last_ws_msg_mono
                            try:
                                async for msg in ws:
                                    if end_mono is not None and time.monotonic() >= end_mono:
                                        break
                                    data = json.loads(msg)
                                    ws_messages_received += 1
                                    last_ws_msg_mono = time.monotonic()
                                    async with lock:
                                        buffer.append(data)
                            except ConnectionClosedError as e:
                                print(f"[warn] websocket closed: {e}")
                                return

                        reader_task = asyncio.create_task(reader())
                        force_reconnect.clear()

                        await load_snapshot(session)

                        try:
                            while True:
                                if end_mono is not None and time.monotonic() >= end_mono:
                                    break
                                if not run_started.is_set() and time.monotonic() >= startup_deadline:
                                    print("[warn] startup deadline exceeded; exiting")
                                    end_mono = time.monotonic()
                                    run_started.set()
                                    break
                                if reader_task.done():
                                    print("[warn] websocket reader stopped; reconnecting")
                                    break
                                if force_reconnect.is_set():
                                    print("[warn] websocket reconnect requested")
                                    await ws.close()
                                    break
                                if (
                                    last_ws_msg_mono
                                    and time.monotonic() - last_ws_msg_mono > 1.0
                                ):
                                    print("[warn] websocket stale; reconnecting")
                                    await ws.close()
                                    break
                                await asyncio.sleep(0.01)
                                need_resync = False
                                async with lock:
                                    if not snapshot_ready:
                                        continue
                                    if not buffer:
                                        continue

                                    if not ws_synced and unsynced_since_mono:
                                        if (
                                            time.monotonic() - unsynced_since_mono
                                            > args.autoresync_seconds
                                        ):
                                            print(
                                                f"[warn] ws unsynced for >{args.autoresync_seconds:.1f}s; resync"
                                            )
                                            need_resync = True
                                            continue

                                    # Step C: discard events <= lastUpdateId
                                    while buffer and buffer[0]["u"] <= last_update_id:
                                        buffer.popleft()

                                    if not ws_synced:
                                        # Step D: find first event matching condition
                                        found_index = None
                                        for i, item in enumerate(buffer):
                                            if (
                                                item["U"]
                                                <= last_update_id + 1
                                                <= item["u"]
                                            ):
                                                found_index = i
                                                break
                                        if found_index is None:
                                            # If we have buffered events but none can sync, resync.
                                            if buffer:
                                                need_resync = True
                                            else:
                                                # No matching event yet; wait for more.
                                                continue
                                        else:
                                            # Apply from the sync point forward
                                            for _ in range(found_index):
                                                buffer.popleft()
                                            apply_event(buffer.popleft())
                                            ws_synced = True

                                    # Step E: apply remaining sequentially
                                    if not need_resync:
                                        while buffer:
                                            item = buffer[0]
                                            if item["U"] == last_update_id + 1:
                                                apply_event(buffer.popleft())
                                            else:
                                                # Gap detected: resync
                                                need_resync = True
                                                break
                            if need_resync:
                                await resync(session)
                        finally:
                            reader_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError, ConnectionClosedError):
                                await reader_task
        except asyncio.CancelledError:
            return

    async def writer_task():
        nonlocal last_update_id, last_event_ts, end_mono
        depth = min(args.levels, 50)
        header = [
            "elapsed_ms",
            "snapshot_ts",
            "event_ts",
            "last_update_id",
            "snapshot_ok",
            "mid",
            "spread",
        ]
        for k in range(1, depth + 1):
            header.extend([f"bid_px_{k}", f"bid_sz_{k}"])
        for k in range(1, depth + 1):
            header.extend([f"ask_px_{k}", f"ask_sz_{k}"])

        start_mono = time.monotonic()
        start_wall_ms = now_ms()
        start_dt = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        symbol_upper = args.symbol.upper()
        if args.output == "auto" or not args.output:
            dir_path = args.out_dir or os.getcwd()
            os.makedirs(dir_path, exist_ok=True)
            temp_name = f"{symbol_upper}_{start_dt}_RUNNING.csv"
            output_path = os.path.join(dir_path, temp_name)
            final_prefix = f"{symbol_upper}_{start_dt}_"
        else:
            output_path = args.output
            final_prefix = None

        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            # Wait for run_started without blocking forever
            while not run_started.is_set():
                if time.monotonic() >= startup_deadline:
                    print("[warn] startup deadline exceeded; exiting")
                    end_mono = time.monotonic()
                    run_started.set()
                    break
                await asyncio.sleep(0.05)

            step_s = args.time_step_ms / 1000.0
            tick_idx = 0
            while True:
                if end_mono is not None and time.monotonic() >= end_mono:
                    break
                next_tick = start_mono + tick_idx * step_s
                sleep_s = max(0.0, (next_tick - time.monotonic()))
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
                elapsed_ms = tick_idx * args.time_step_ms
                snapshot_ts = start_wall_ms + elapsed_ms
                tick_idx += 1

                async with lock:
                    snapshot_ok = int(snapshot_ready and bool(bids) and bool(asks))
                    if snapshot_ok:
                        bids_sorted, asks_sorted = sorted_levels(
                            bids, asks, depth
                        )
                        best_bid = bids_sorted[0][0] if bids_sorted else None
                        best_ask = asks_sorted[0][0] if asks_sorted else None
                        if best_bid is None or best_ask is None:
                            mid = float("nan")
                            spread = float("nan")
                        else:
                            mid = (best_bid + best_ask) / 2.0
                            spread = best_ask - best_bid
                        event_ts = last_event_ts
                        update_id = last_update_id
                    else:
                        bids_sorted = []
                        asks_sorted = []
                        mid = float("nan")
                        spread = float("nan")
                        event_ts = 0
                        update_id = 0
                    row = [
                        elapsed_ms,
                        snapshot_ts,
                        event_ts,
                        update_id,
                        snapshot_ok,
                        mid,
                        spread,
                    ]
                    for k in range(depth):
                        if k < len(bids_sorted):
                            row.extend([bids_sorted[k][0], bids_sorted[k][1]])
                        else:
                            row.extend([float("nan"), 0])
                    for k in range(depth):
                        if k < len(asks_sorted):
                            row.extend([asks_sorted[k][0], asks_sorted[k][1]])
                        else:
                            row.extend([float("nan"), 0])
                    writer.writerow(row)
                    f.flush()
        if final_prefix is not None:
            end_dt = time.strftime("%Y%m%d-%H%M%S", time.localtime())
            final_name = f"{final_prefix}{end_dt}.csv"
            final_path = os.path.join(os.path.dirname(output_path), final_name)
            if os.path.exists(final_path):
                base, ext = os.path.splitext(final_path)
                suffix = 1
                while os.path.exists(f"{base}_{suffix}{ext}"):
                    suffix += 1
                final_path = f"{base}_{suffix}{ext}"
            os.replace(output_path, final_path)

    async def debug_task():
        nonlocal end_mono
        while True:
            if end_mono is not None and time.monotonic() >= end_mono:
                break
            if not run_started.is_set() and time.monotonic() >= startup_deadline:
                print("[warn] startup deadline exceeded; exiting")
                end_mono = time.monotonic()
                run_started.set()
                break
            await asyncio.sleep(1.0)
            async with lock:
                best_bid = max(bids) if bids else None
                best_ask = min(asks) if asks else None
                buffer_len = len(buffer)
                staleness = (
                    now_ms() - last_event_ts if last_event_ts else float("nan")
                )
                print(
                    f"[dbg] ws_msgs={ws_messages_received} "
                    f"buffer_len={buffer_len} "
                    f"snapshot_ready={snapshot_ready} "
                    f"ws_synced={ws_synced} "
                    f"last_update_id={last_update_id} "
                    f"bb/ba={best_bid}/{best_ask} "
                    f"staleness_ms={staleness}"
                )
                if (
                    last_applied_mono
                    and time.monotonic() - last_applied_mono
                    > args.warn_stale_seconds
                ):
                    print(
                        f"[warn] no updates applied for >{args.warn_stale_seconds:.1f}s"
                    )
                if (
                    last_applied_mono
                    and time.monotonic() - last_applied_mono
                    > args.max_stale_seconds
                ):
                    print(
                        f"[warn] stale for >{args.max_stale_seconds}s; stopping"
                    )
                    end_mono = time.monotonic()
                    run_started.set()
                    break
                if (
                    last_ws_msg_mono
                    and time.monotonic() - last_ws_msg_mono
                    > args.warn_stale_seconds
                ):
                    print(
                        f"[warn] no WS messages received for >{args.warn_stale_seconds:.1f}s"
                    )
                    force_reconnect.set()
                if ws_messages_received == 0:
                    print("[warn] no WS messages received yet")

    consumer = asyncio.create_task(ws_consumer_task())
    writer = asyncio.create_task(writer_task())
    debugger = asyncio.create_task(debug_task())

    await writer
    consumer.cancel()
    debugger.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await consumer
    with contextlib.suppress(asyncio.CancelledError):
        await debugger


def main():
    try:
        asyncio.run(stream_lob())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
