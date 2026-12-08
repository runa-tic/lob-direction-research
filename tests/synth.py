"""Synthetic order-book recordings for tests. Nothing here is market data.

A recording is a book CSV in the collector's layout plus a sibling trade tape:
    {venue}_{BASE}USDPERP_{date}.csv
    {venue}_{BASE}USDPERP_trades_{date}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ALL_FEATURES = [
    "depth_imbalance", "spread", "obi", "microprice", "vol", "ema", "rsi",
    "funding", "oi", "mark", "trade_imb", "trade_vol", "trade_vwap",
]
T0 = 1_780_000_000_000  # an arbitrary epoch in ms
STEP_MS = 100


def make_book(n=1200, levels=5, center=100.0, tick=0.01, seed=0):
    """A book on a tick grid whose mid moves in occasional multi-tick jumps."""
    rng = np.random.default_rng(seed)
    jump = np.rint(rng.normal(0.0, 6.0, size=n)).astype(np.int64)
    moves = np.where(rng.random(n) < 0.15, jump, 0)
    walk = np.cumsum(moves)
    best_bid = center + tick * walk
    best_ask = best_bid + tick * np.where(rng.random(n) < 0.9, 1, 2)
    cols = {
        "timestamp": T0 + STEP_MS * np.arange(n),
        "event_ts": T0 + STEP_MS * np.arange(n) - 40,
        "last_update_id": np.arange(n) + 1,
        "snapshot_ok": np.ones(n, dtype=np.int64),
        "mid": (best_bid + best_ask) / 2.0,
        "spread": best_ask - best_bid,
    }
    bid_off = np.zeros(n)
    ask_off = np.zeros(n)
    for k in range(1, levels + 1):
        if k > 1:
            bid_off = bid_off + tick * rng.integers(1, 3, size=n)
            ask_off = ask_off + tick * rng.integers(1, 3, size=n)
        cols[f"bid_px_{k}"] = best_bid - bid_off
        cols[f"ask_px_{k}"] = best_ask + ask_off
        cols[f"bid_sz_{k}"] = np.round(rng.lognormal(0.0, 1.0, size=n), 4) + 0.001
        cols[f"ask_sz_{k}"] = np.round(rng.lognormal(0.0, 1.0, size=n), 4) + 0.001
    mid = cols["mid"]
    cols["funding_rate"] = 1e-4 * (1.0 + 0.2 * np.sin(np.arange(n) / 200.0))
    cols["open_interest"] = 1e6 * (1.0 + 1e-4 * np.cumsum(rng.normal(0.0, 0.2, size=n)))
    cols["mark_price"] = mid * (1.0 + 2e-5 * rng.normal(0.0, 1.0, size=n))
    return pd.DataFrame(cols)


def make_trades(book, n_trades=900, seed=1, poll_ms=None):
    """A tape drawn inside the book's time span.

    event_ts is the exchange trade time. timestamp is the recorder's write time:
    event_ts plus a small delay, or, with poll_ms, the next poll boundary after
    it (a tape fetched in batches, as a REST poll produces).
    """
    rng = np.random.default_rng(seed)
    t_lo, t_hi = int(book["timestamp"].iloc[0]), int(book["timestamp"].iloc[-1])
    event = np.sort(rng.integers(t_lo, t_hi, size=n_trades))
    idx = np.clip(np.searchsorted(book["timestamp"].to_numpy(), event) - 1, 0, len(book) - 1)
    buy = rng.random(n_trades) < 0.5
    px = np.where(buy, book["ask_px_1"].to_numpy()[idx], book["bid_px_1"].to_numpy()[idx])
    if poll_ms:
        local = (event // poll_ms + 1) * poll_ms + 50
    else:
        local = event + 30
    return pd.DataFrame({
        "timestamp": local,
        "event_ts": event,
        "px": px,
        "sz": np.round(rng.lognormal(-1.0, 1.0, size=n_trades), 4) + 0.001,
        "side": np.where(buy, "buy", "sell"),
    })


def mirror_book(book, levels, center):
    """The same market reflected about a constant price: every bid becomes an ask."""
    m = book.copy()
    for k in range(1, levels + 1):
        m[f"bid_px_{k}"] = 2 * center - book[f"ask_px_{k}"]
        m[f"ask_px_{k}"] = 2 * center - book[f"bid_px_{k}"]
        m[f"bid_sz_{k}"] = book[f"ask_sz_{k}"]
        m[f"ask_sz_{k}"] = book[f"bid_sz_{k}"]
    m["mid"] = 2 * center - book["mid"]
    m["mark_price"] = 2 * center - book["mark_price"]
    m["funding_rate"] = -book["funding_rate"]
    return m


def mirror_trades(trades, center):
    m = trades.copy()
    m["px"] = 2 * center - trades["px"]
    m["side"] = np.where(trades["side"] == "buy", "sell", "buy")
    return m


def write_recording(folder, book, trades, venue="binance", base="BTC", date="20260101"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    book_path = folder / f"{venue}_{base}USDPERP_{date}.csv"
    book.to_csv(book_path, index=False)
    trades.to_csv(folder / f"{venue}_{base}USDPERP_trades_{date}.csv", index=False)
    return book_path


def load(T, path, levels, features=None, **kw):
    """load_features with the knobs the tests do not vary held fixed."""
    return T.load_features(
        str(path), levels, STEP_MS, 0, "mid", "log", False, 1e-5, 1e-3,
        list(features or ALL_FEATURES), 50, 20, 14, **kw,
    )


def channel_names(features=None):
    feats = set(features or ALL_FEATURES)
    return ["bid_px", "bid_sz", "ask_px", "ask_sz"] + [f for f in ALL_FEATURES if f in feats]
