#!/usr/bin/env python3
"""
Baseline CNN-LSTM for LOB mid-price direction classification.

Input: CSV from binance_lob_stream.py
Targets: 3-class {down, flat, up} based on deadband in bps.
"""

import argparse
import math
import sys
from pathlib import Path
from typing import List, Tuple

# Force UTF-8 stdout — file paths and any non-ASCII metadata otherwise crash
# print() on Windows where the default console codec is cp1252. Set early so
# every subsequent print is safe.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


# Feature-pipeline switches. The first value of each is the behaviour of every
# checkpoint saved before the switch existed, so a checkpoint with no stored
# config is read as having used it.
FEATURE_SCALES = ("raw", "bp")
TRADE_CLOCKS = ("local", "event")
FLIP_SPECS = ("fixed", "legacy")

# Channels that hold a relative price or a rate. Under --feature-scale bp they are
# expressed in basis points; sizes, imbalances, rsi and trade_vol are already O(1)
# and are left alone.
BP_SCALED_FEATURES = (
    "spread", "microprice", "vol", "ema", "funding", "oi", "mark", "trade_vwap",
)

# What a bid-ask mirror does to each optional feature. Anything not listed is
# symmetric (spread, vol, oi, trade_vol) and passes through unchanged.
FLIP_NEGATE = (
    "depth_imbalance", "obi", "microprice", "ema", "funding", "mark",
    "trade_imb", "trade_vwap",
)
FLIP_COMPLEMENT = ("rsi",)  # rsi/100 lies in [0, 1]; its mirror is 1 - rsi
# The pre-fix spec: microprice, ema and rsi were treated as symmetric.
FLIP_NEGATE_LEGACY = (
    "depth_imbalance", "obi", "funding", "mark", "trade_imb", "trade_vwap",
)
OPTIONAL_FEATURE_ORDER = (
    "depth_imbalance", "spread", "obi", "microprice", "vol", "ema", "rsi",
    "funding", "oi", "mark", "trade_imb", "trade_vol", "trade_vwap",
)

# The arguments that fix how inputs and labels are built. They are saved in every
# new checkpoint so an evaluation can refuse a mismatch.
CONFIG_KEYS = (
    "levels", "time_steps", "time_step_ms", "price_norm", "volume_norm",
    "features", "feature_scale", "vol_window", "ema_span", "rsi_period",
    "trade_window_ms", "trade_clock", "trade_delay_ms",
)
# Recorded for the record only; not compared at evaluation time.
CONFIG_INFO_KEYS = (
    "horizon_ms", "deadband_bp", "flip_spec", "augment", "class_weights",
    "early_stop_metric", "min_delta", "min_trades_frac", "fee_bp", "seed", "lr",
    "batch_size",
)


def _norm_features(value) -> str:
    """Canonical form of a feature list for comparison: order and spacing ignored."""
    if isinstance(value, str):
        value = value.split(",")
    return ",".join(sorted(f.strip() for f in value if f and f.strip()))


def run_config(args) -> dict:
    """The input-defining arguments of a run, as plain values for a checkpoint."""
    cfg = {}
    for key in CONFIG_KEYS + CONFIG_INFO_KEYS:
        if not hasattr(args, key):
            continue
        value = getattr(args, key)
        cfg[key] = _norm_features(value) if key == "features" else value
    return cfg


def config_mismatches(saved, args) -> List[str]:
    """Differences between a checkpoint's stored config and the current arguments.

    A checkpoint with no stored config predates these switches, so it is read as
    the first value of each: raw scale, local trade clock.
    """
    legacy = {"feature_scale": FEATURE_SCALES[0], "trade_clock": TRADE_CLOCKS[0],
              "trade_delay_ms": None}
    saved = saved if saved is not None else legacy
    out = []
    for key in CONFIG_KEYS:
        if key not in saved or not hasattr(args, key):
            continue
        want, have = saved[key], getattr(args, key)
        if key == "features":
            want, have = _norm_features(want), _norm_features(have)
        if want != have:
            out.append(f"{key}: checkpoint={want!r} now={have!r}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN-LSTM on LOB CSV.")
    p.add_argument("--csv", required=False, help="Path to LOB CSV.")
    p.add_argument(
        "--train-csvs",
        default=None,
        help="Comma-separated CSVs for pooled training (overrides --csv).",
    )
    p.add_argument(
        "--val-csvs",
        default=None,
        help="Comma-separated CSVs for a forward (date-based) validation holdout. "
             "When set, the full --train-csvs are used for training (--train-frac "
             "ignored) and these CSVs become the validation set — avoids the "
             "cross-venue temporal-overlap leakage a per-file %% split causes.",
    )
    p.add_argument(
        "--test-csv",
        default=None,
        help="Optional test CSV for cross-asset evaluation.",
    )
    p.add_argument(
        "--test-csvs",
        default=None,
        help="Comma-separated CSVs for pooled test evaluation.",
    )
    p.add_argument("--levels", type=int, default=5, help="Top levels to use.")
    p.add_argument("--time-steps", type=int, default=10, help="Sequence length.")
    p.add_argument(
        "--horizon-ms",
        type=int,
        default=1000,
        help="Prediction horizon in ms.",
    )
    p.add_argument(
        "--horizon-sweep",
        default=None,
        help="Comma-separated horizons (ms) to sweep.",
    )
    p.add_argument(
        "--sweep-summary",
        action="store_true",
        help="Only print best result per horizon (by win_rate).",
    )
    p.add_argument(
        "--time-step-ms",
        type=int,
        default=100,
        help="Sampling interval in ms (must match data).",
    )
    p.add_argument(
        "--deadband-bp",
        type=float,
        default=5.0,
        help="Deadband in basis points for flat class.",
    )
    p.add_argument(
        "--auto-deadband",
        action="store_true",
        help="Search deadband to target flat fraction.",
    )
    p.add_argument(
        "--target-flat",
        type=float,
        default=-1.0,
        help="Target flat class fraction when auto-deadband is on. Use -1 to match val split.",
    )
    p.add_argument(
        "--deadband-min",
        type=float,
        default=0.1,
        help="Min deadband (bp) for auto search.",
    )
    p.add_argument(
        "--deadband-max",
        type=float,
        default=2.0,
        help="Max deadband (bp) for auto search.",
    )
    p.add_argument(
        "--deadband-steps",
        type=int,
        default=20,
        help="Number of candidate deadbands in search.",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--progress",
        action="store_true",
        default=True,
        help="Print batch progress during training.",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=200,
        help="Print progress every N batches.",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=1,
        help="Time-series CV folds (expanding train, rolling val).",
    )
    p.add_argument(
        "--early-stop",
        type=int,
        default=3,
        help="Stop if no val_win_rate improvement for this many epochs.",
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=1e-6,
        help="Smallest gain in the selection metric that counts as a new best epoch. "
             "The default keeps the historical behaviour, where noise-level gains "
             "reset the early-stop counter; set it near the metric's epoch-to-epoch "
             "noise to stop that.",
    )
    p.add_argument(
        "--min-trades-frac",
        type=float,
        default=0.0,
        help="Minimum fraction of samples that must be trades for win_rate to count.",
    )
    p.add_argument(
        "--price-norm",
        default="mid",
        choices=["mid", "none"],
        help="Price normalization scheme.",
    )
    p.add_argument(
        "--volume-norm",
        default="log",
        choices=["log", "zscore", "none"],
        help="Volume normalization scheme.",
    )
    p.add_argument(
        "--kalman",
        action="store_true",
        help="Apply Kalman smoothing to mid and sizes.",
    )
    p.add_argument("--kalman-q", type=float, default=1e-5)
    p.add_argument("--kalman-r", type=float, default=1e-3)
    p.add_argument(
        "--features",
        default="spread,obi,depth_imbalance,microprice,vol,ema,rsi",
        help="Comma-separated extra features. Perp aux: funding,oi,mark. "
             "Trade-flow (needs sibling trades CSV): trade_imb,trade_vol,trade_vwap.",
    )
    p.add_argument("--trade-window-ms", type=int, default=1000,
                   help="Trailing wall-clock window (ms) for trade-flow features "
                        "(trade_imb/trade_vol/trade_vwap).")
    p.add_argument(
        "--feature-scale",
        default="raw",
        choices=FEATURE_SCALES,
        help="Units of the relative-price channels. 'raw' = fractions computed in "
             "float32, the scale every checkpoint saved before this option was "
             "trained on. 'bp' = the same quantities in basis points, computed in "
             "float64 and cast at the end, which puts price offsets, spread, "
             "microprice, vol, ema, funding, oi, mark and trade_vwap on the same "
             "order of magnitude as the size and imbalance channels. Evaluate a "
             "checkpoint with the scale it was trained on.",
    )
    p.add_argument(
        "--trade-clock",
        default="local",
        choices=TRADE_CLOCKS,
        help="Which trade-tape clock the trade-flow window uses. 'local' = the "
             "recorder's write time (historical behaviour). 'event' = the exchange "
             "trade time plus --trade-delay-ms, an emulation of a streamed tape for "
             "recordings whose tape was polled in batches. It is not look-ahead-free "
             "unless the delay is at least the real feed latency.",
    )
    p.add_argument(
        "--trade-delay-ms",
        default=None,
        help="Feed delay added to the exchange trade time under --trade-clock event. "
             "One number for every file, or a per-venue list such as "
             "'binance:400,mexc:500'; a venue the list leaves out keeps the local "
             "clock. Required with --trade-clock event; no default.",
    )
    p.add_argument("--vol-window", type=int, default=50)
    p.add_argument("--ema-span", type=int, default=20)
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument(
        "--class-weights",
        default="inverse",
        choices=["none", "inverse", "sqrt_inv"],
        help="Class weight scheme for loss.",
    )
    p.add_argument(
        "--trim-stale-seconds",
        type=int,
        default=60,
        help="Trim trailing rows if last_update_id is flat this long.",
    )
    p.add_argument(
        "--augment",
        action="store_true",
        help="Apply bid-ask flip augmentation to training batches.",
    )
    p.add_argument(
        "--flip-spec",
        default="fixed",
        choices=FLIP_SPECS,
        help="Which features the bid-ask flip mirrors. 'fixed' also mirrors "
             "microprice and ema (negated) and rsi (1 - rsi). 'legacy' leaves those "
             "three unflipped while the label is flipped, as every run before this "
             "option did; use it only to reproduce those runs.",
    )
    p.add_argument(
        "--early-stop-metric",
        default="win_rate",
        choices=["win_rate", "epnl", "cost_epnl"],
        help="Validation metric used for early stopping and model selection. "
             "cost_epnl = fee-aware expected bp/opportunity (needs --fee-bp).",
    )
    p.add_argument(
        "--fee-bp",
        type=float,
        default=4.4,
        help="Round-trip fee in bp charged per directional trade when computing "
             "cost_epnl (Binance perp taker ~4.4bp round trip).",
    )
    p.add_argument(
        "--prior-init",
        action="store_true",
        help="Initialize output layer bias with log(class prior) to skip the flat-attractor warm-up.",
    )
    p.add_argument(
        "--save-ckpt",
        default=None,
        help="Path to save a full training checkpoint after each epoch.",
    )
    p.add_argument(
        "--resume-ckpt",
        default=None,
        help="Path to a checkpoint saved by --save-ckpt; resumes training from that epoch.",
    )
    return p.parse_args()


def render_progress_bar(
    epoch: int, batch_idx: int, total_batches: int, loss: float, width: int = 30
) -> None:
    total_batches = max(1, total_batches)
    frac = min(1.0, batch_idx / total_batches)
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    msg = (
        f"\rEpoch {epoch} [{bar}] {batch_idx}/{total_batches} "
        f"({frac*100:5.1f}%) loss={loss:.4f}"
    )
    sys.stdout.write(msg)
    sys.stdout.flush()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_columns(levels: int) -> Tuple[List[str], List[str], List[str], List[str]]:
    bid_px = [f"bid_px_{k}" for k in range(1, levels + 1)]
    bid_sz = [f"bid_sz_{k}" for k in range(1, levels + 1)]
    ask_px = [f"ask_px_{k}" for k in range(1, levels + 1)]
    ask_sz = [f"ask_sz_{k}" for k in range(1, levels + 1)]
    return bid_px, bid_sz, ask_px, ask_sz


def kalman_1d(x: np.ndarray, q: float, r: float) -> np.ndarray:
    # Simple scalar Kalman filter with constant model.
    n = x.shape[0]
    if n == 0:
        return x
    xhat = np.zeros_like(x, dtype=np.float32)
    P = 1.0
    xhat[0] = x[0]
    for i in range(1, n):
        # predict
        P = P + q
        # update
        K = P / (P + r)
        xhat[i] = xhat[i - 1] + K * (x[i] - xhat[i - 1])
        P = (1 - K) * P
    return xhat


def repeat_scalar_feature(x: np.ndarray, levels: int) -> np.ndarray:
    # NOTE: scalar features (spread, obi, vol, ema, rsi, microprice) are
    # broadcast across the L (book-levels) axis so they slot into the same
    # (T, C, L) tensor as the per-level price/size channels. The Conv1d along
    # L on a constant-broadcast channel just reduces to a scaled-and-biased
    # constant after AdaptiveMaxPool1d — so the feature passes through, but
    # the spatial conv on those channels is essentially wasted capacity.
    # A cleaner architecture would have two heads (per-level LOB → CNN; scalars
    # → direct concat at the LSTM input). Deferred until we change *one*
    # experimental variable at a time; refactoring here would invalidate any
    # `--resume-ckpt` from H1.
    return np.repeat(x[:, None], levels, axis=1)


def compute_rsi(series: np.ndarray, period: int) -> np.ndarray:
    if series.size == 0:
        return series
    delta = np.diff(series, prepend=series[0])
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up).ewm(alpha=1.0 / period, adjust=False).mean()
    roll_down = pd.Series(down).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.to_numpy(dtype=np.float32)


def build_flip_spec(
    features: List[str],
    flip_spec: str = "fixed",
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[int], List[int]]:
    """Return (swap_pairs, swap_negate_pairs, negate_channels, complement_channels)
    for bid-ask flip augmentation.

    Channel layout mirrors load_features append order:
      0: bid_px, 1: bid_sz, 2: ask_px, 3: ask_sz,
      then optional features in declaration order.

    Price channels (0, 2) are mid-relative: bid_px_n < 0, ask_px_n > 0.
    Swapping them without negation would leave bids positive and asks negative —
    a structurally invalid order book.  They must be swapped AND negated so the
    sign convention stays correct after the flip.

    Size channels (1, 3) are always positive — plain swap is sufficient.
    Directional scalar features negate in place: their sign encodes direction, so
    a mirrored book must flip it to stay self-consistent. That is depth_imbalance,
    obi, funding, mark, and also microprice and ema: reflecting the book about the
    mid sends the microprice to 2*mid - micro and the price path's EMA deviation to
    its negative. rsi/100 is directional too but lives in [0, 1], so its mirror is
    the complement 1 - rsi. Symmetric features (spread, vol, oi) are unchanged —
    oi is a relative *change* magnitude, direction-agnostic.

    Trade-flow features mirror the same rule: trade_imb (signed order-flow
    imbalance) and trade_vwap (taker VWAP deviation from mid) are directional →
    negate on flip; trade_vol (total traded volume) is a magnitude → unchanged.

    flip_spec="legacy" reproduces the spec used before microprice, ema and rsi were
    mirrored: those three stayed as they were while the label flipped. Keep it for
    reproducing earlier runs only.

    The feature order (OPTIONAL_FEATURE_ORDER) MUST match the append order in
    load_features.
    """
    if flip_spec not in FLIP_SPECS:
        raise ValueError(f"flip_spec must be one of {FLIP_SPECS}, got {flip_spec!r}")
    negate = FLIP_NEGATE if flip_spec == "fixed" else FLIP_NEGATE_LEGACY
    complement = FLIP_COMPLEMENT if flip_spec == "fixed" else ()
    swap_pairs = [(1, 3)]        # bid_sz ↔ ask_sz: plain swap (sizes always positive)
    swap_negate_pairs = [(0, 2)] # bid_px ↔ ask_px: swap + negate (sign encodes side of mid)
    negate_channels: List[int] = []
    complement_channels: List[int] = []
    ch = 4
    feat_set = {f.strip() for f in features}
    for feat in OPTIONAL_FEATURE_ORDER:
        if feat in feat_set:
            if feat in negate:
                negate_channels.append(ch)
            elif feat in complement:
                complement_channels.append(ch)
            ch += 1
    return swap_pairs, swap_negate_pairs, negate_channels, complement_channels


def apply_flip(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    swap_pairs: List[Tuple[int, int]],
    swap_negate_pairs: List[Tuple[int, int]],
    negate_channels: List[int],
    complement_channels: List[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mirror bid and ask for the samples selected by a boolean mask.

    x: (B, T, C, L), y: (B,) class labels {0=down, 1=flat, 2=up}, mask: (B,) bool.
    Returns modified clones; the inputs are not mutated.
    """
    if not mask.any():
        return x, y
    x = x.clone()
    for i, j in swap_pairs:                          # sizes: plain swap
        tmp = x[mask, :, i, :].clone()
        x[mask, :, i, :] = x[mask, :, j, :]
        x[mask, :, j, :] = tmp
    for i, j in swap_negate_pairs:                   # prices: swap + negate
        tmp = x[mask, :, i, :].clone()
        x[mask, :, i, :] = -x[mask, :, j, :]
        x[mask, :, j, :] = -tmp
    for c in negate_channels:                        # directional scalars: negate
        x[mask, :, c, :] = -x[mask, :, c, :]
    for c in complement_channels:                    # [0, 1] oscillators: 1 - x
        x[mask, :, c, :] = 1.0 - x[mask, :, c, :]
    y = y.clone()
    y[mask] = 2 - y[mask]  # 0↔2, flat(1) is self-inverse
    return x, y


def bid_ask_flip_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    swap_pairs: List[Tuple[int, int]],
    swap_negate_pairs: List[Tuple[int, int]],
    negate_channels: List[int],
    complement_channels: List[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flip bid and ask sides for a random half of the batch.

    x: (B, T, C, L) — feature tensor already on device
    y: (B,)          — class labels {0=down, 1=flat, 2=up}
    Returns modified (x, y) clones; originals are not mutated.
    """
    mask = torch.rand(x.size(0), device=x.device) < 0.5
    return apply_flip(
        x, y, mask, swap_pairs, swap_negate_pairs, negate_channels, complement_channels
    )


def resolve_trade_delay(spec, path: str):
    """Delay in ms for one recording file from a --trade-delay-ms value.

    The value is one number for every file, or a per-venue list such as
    'binance:400,mexc:500', matched on the '{venue}_' prefix of the file name.
    Returns None when no value was given, and also for a file whose venue a
    per-venue list does not name: that venue keeps the recorder's clock, which is
    the right reading for a venue whose tape was streamed, not polled.
    """
    if spec is None or str(spec).strip() == "":
        return None
    spec = str(spec).strip()
    if ":" not in spec:
        return int(spec)
    name = Path(path).name.lower()
    for part in spec.split(","):
        venue, _, ms = part.partition(":")
        if venue.strip() and name.startswith(venue.strip().lower().replace("-", "") + "_"):
            return int(ms)
    return None


def choose_deadband(
    mid: np.ndarray,
    time_steps: int,
    horizon_steps: int,
    target_flat: float,
    deadband_min: float,
    deadband_max: float,
    steps: int,
) -> float:
    t = len(mid) - time_steps - horizon_steps + 1
    if t <= 0:
        return deadband_max
    idx = np.arange(time_steps - 1, time_steps - 1 + t)
    future = idx + horizon_steps
    mid_now = mid[idx]
    mid_future = mid[future]
    delta_bp = (mid_future - mid_now) / mid_now * 1e4
    candidates = np.linspace(deadband_min, deadband_max, steps)
    best = float(candidates[0])
    best_err = 1e9
    for d in candidates:
        flat = np.mean(np.abs(delta_bp) <= d)
        err = abs(flat - target_flat)
        if err < best_err:
            best_err = err
            best = float(d)
    return best


def flat_fraction(
    mid: np.ndarray,
    time_steps: int,
    horizon_steps: int,
    deadband: float,
    train_frac: float,
    split: str,
) -> float:
    t = len(mid) - time_steps - horizon_steps + 1
    if t <= 0:
        return 0.0
    idx = np.arange(time_steps - 1, time_steps - 1 + t)
    future = idx + horizon_steps
    mid_now = mid[idx]
    mid_future = mid[future]
    delta_bp = (mid_future - mid_now) / mid_now * 1e4
    train_end = int(t * train_frac)
    if split == "val":
        delta_bp = delta_bp[train_end:]
    else:
        delta_bp = delta_bp[:train_end]
    if delta_bp.size == 0:
        return 0.0
    return float((np.abs(delta_bp) <= deadband).mean())


def label_counts(mid: np.ndarray, time_steps: int, horizon_steps: int, deadband: float):
    t = len(mid) - time_steps - horizon_steps + 1
    if t <= 0:
        return np.zeros(3, dtype=np.int64)
    idx = np.arange(time_steps - 1, time_steps - 1 + t)
    future = idx + horizon_steps
    mid_now = mid[idx]
    mid_future = mid[future]
    delta_bp = (mid_future - mid_now) / mid_now * 1e4
    down = np.sum(delta_bp < -deadband)
    up = np.sum(delta_bp > deadband)
    flat = delta_bp.size - down - up
    return np.array([down, flat, up], dtype=np.int64)


def load_features(
    path: str,
    levels: int,
    time_step_ms: int,
    trim_stale_seconds: int,
    price_norm: str,
    volume_norm: str,
    kalman: bool,
    kalman_q: float,
    kalman_r: float,
    features: List[str],
    vol_window: int,
    ema_span: int,
    rsi_period: int,
    train_frac: float = 1.0,
    trade_window_ms: int = 1000,
    feature_scale: str = "raw",
    trade_clock: str = "local",
    trade_delay_ms=None,
) -> Tuple[np.ndarray, np.ndarray]:
    if feature_scale not in FEATURE_SCALES:
        raise ValueError(f"feature_scale must be one of {FEATURE_SCALES}, got {feature_scale!r}")
    if trade_clock not in TRADE_CLOCKS:
        raise ValueError(f"trade_clock must be one of {TRADE_CLOCKS}, got {trade_clock!r}")
    # raw: float32 arithmetic on fractions, exactly as before this switch existed.
    # bp:  float64 arithmetic, relative prices and rates in basis points, cast to
    #      float32 per channel. float64 matters as much as the unit: at a price of
    #      1e5 a float32 holds prices to about 0.004, which is several percent of a
    #      one-tick half-spread, so top-of-book offsets, spread and microprice are
    #      visibly quantised on the raw path.
    bp = feature_scale == "bp"
    ft = np.float64 if bp else np.float32

    def _rel(x):
        return x * 1e4 if bp else x

    def _ch(x):
        return x.astype(np.float32) if bp else x

    df = pd.read_csv(path)
    if "snapshot_ok" in df.columns:
        df = df[df["snapshot_ok"] == 1]
    if trim_stale_seconds > 0 and "last_update_id" in df.columns:
        stale_ticks = int((trim_stale_seconds * 1000) / time_step_ms)
        if stale_ticks > 0 and len(df) > stale_ticks:
            last_update = df["last_update_id"].to_numpy()
            changes = np.where(np.diff(last_update) != 0)[0]
            if changes.size > 0:
                last_change_idx = changes[-1] + 1
                if len(df) - last_change_idx >= stale_ticks:
                    df = df.iloc[: last_change_idx].reset_index(drop=True)

    bid_px, bid_sz, ask_px, ask_sz = build_columns(levels)
    required = ["mid"] + bid_px + bid_sz + ask_px + ask_sz
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required).reset_index(drop=True)

    mid = df["mid"].to_numpy(dtype=ft)
    bid_px_v = df[bid_px].to_numpy(dtype=ft)
    ask_px_v = df[ask_px].to_numpy(dtype=ft)
    bid_sz_v = df[bid_sz].to_numpy(dtype=ft).copy()
    ask_sz_v = df[ask_sz].to_numpy(dtype=ft).copy()

    if kalman:
        mid = kalman_1d(mid, kalman_q, kalman_r)
        for i in range(bid_sz_v.shape[1]):
            bid_sz_v[:, i] = kalman_1d(bid_sz_v[:, i], kalman_q, kalman_r)
            ask_sz_v[:, i] = kalman_1d(ask_sz_v[:, i], kalman_q, kalman_r)

    # Price normalization
    if price_norm == "mid":
        bid_px_n = _rel(bid_px_v / mid[:, None] - 1.0)
        ask_px_n = _rel(ask_px_v / mid[:, None] - 1.0)
    else:
        bid_px_n = bid_px_v
        ask_px_n = ask_px_v

    # Volume normalization
    if volume_norm == "log":
        bid_sz_n = np.log1p(bid_sz_v)
        ask_sz_n = np.log1p(ask_sz_v)
    elif volume_norm == "zscore":
        stats_end = max(1, int(len(bid_sz_v) * train_frac))
        bid_mean = bid_sz_v[:stats_end].mean(axis=0, keepdims=True)
        bid_std = bid_sz_v[:stats_end].std(axis=0, keepdims=True) + 1e-6
        ask_mean = ask_sz_v[:stats_end].mean(axis=0, keepdims=True)
        ask_std = ask_sz_v[:stats_end].std(axis=0, keepdims=True) + 1e-6
        bid_sz_n = (bid_sz_v - bid_mean) / bid_std
        ask_sz_n = (ask_sz_v - ask_mean) / ask_std
    else:
        bid_sz_n = bid_sz_v
        ask_sz_n = ask_sz_v

    # Base channels
    channels = [_ch(bid_px_n), _ch(bid_sz_n), _ch(ask_px_n), _ch(ask_sz_n)]

    feats_to_add = {f.strip() for f in features if f.strip()}
    eps = 1e-12

    if "depth_imbalance" in feats_to_add:
        imb = (bid_sz_v - ask_sz_v) / (bid_sz_v + ask_sz_v + eps)
        channels.append(_ch(imb))

    best_bid = bid_px_v[:, 0]
    best_ask = ask_px_v[:, 0]
    spread = best_ask - best_bid

    if "spread" in feats_to_add:
        spread_rel = spread / (mid + eps)
        channels.append(repeat_scalar_feature(_ch(_rel(spread_rel)), levels))

    if "obi" in feats_to_add:
        bid_depth = bid_sz_v.sum(axis=1)
        ask_depth = ask_sz_v.sum(axis=1)
        obi = (bid_depth - ask_depth) / (bid_depth + ask_depth + eps)
        channels.append(repeat_scalar_feature(_ch(obi), levels))

    if "microprice" in feats_to_add:
        bid_sz1 = bid_sz_v[:, 0]
        ask_sz1 = ask_sz_v[:, 0]
        micro = (best_ask * bid_sz1 + best_bid * ask_sz1) / (bid_sz1 + ask_sz1 + eps)
        micro_rel = micro / (mid + eps) - 1.0
        channels.append(repeat_scalar_feature(_ch(_rel(micro_rel)), levels))

    if "vol" in feats_to_add:
        logret = np.diff(np.log(mid + eps), prepend=np.log(mid[0] + eps))
        vol = pd.Series(logret).rolling(vol_window).std().to_numpy(dtype=ft)
        channels.append(repeat_scalar_feature(_ch(_rel(vol)), levels))

    if "ema" in feats_to_add:
        # adjust=False makes this purely recursive: y[t] = α·x[t] + (1-α)·y[t-1].
        # So y[t] depends only on x[0..t] — no leakage from future rows, even
        # though we compute it on the full series here. (Same is true for RSI
        # below, which also uses ewm(adjust=False).)
        ema = pd.Series(mid).ewm(span=ema_span, adjust=False).mean().to_numpy(dtype=ft)
        ema_rel = (mid - ema) / (mid + eps)
        channels.append(repeat_scalar_feature(_ch(_rel(ema_rel)), levels))

    if "rsi" in feats_to_add:
        rsi = compute_rsi(mid, rsi_period) / 100.0
        channels.append(repeat_scalar_feature(rsi, levels))

    # ── Perp-native auxiliary signals ────────────────────────────────────────
    # Recorded by the collector / live worker (funding_rate, open_interest,
    # mark_price). Optional: spot CSVs and pre-aux recordings lack these columns.
    # Each is a slow, book-external scalar broadcast across levels like the other
    # scalar features. Requested-but-missing is a HARD ERROR (not a silent skip)
    # so every file in a pooled run produces the same channel count — otherwise
    # ConcatDataset would try to stack tensors with mismatched C dimensions.
    def _require_col(col: str, feat: str) -> np.ndarray:
        if col not in df.columns:
            raise ValueError(
                f"Feature '{feat}' requested but column '{col}' is missing in {path}. "
                f"Use perp recordings that carry the aux columns, or drop '{feat}' "
                f"from --features."
            )
        return df[col].to_numpy(dtype=ft)

    if "funding" in feats_to_add:
        # Funding rate is already a small signed rate (~1e-4). Its sign encodes
        # directional positioning pressure (positive = longs pay shorts). Used raw
        # under --feature-scale raw, where the first conv has to scale it up from
        # ~1e-4 on its own; in basis points under --feature-scale bp.
        funding = _require_col("funding_rate", "funding")
        channels.append(repeat_scalar_feature(_ch(_rel(funding)), levels))

    if "oi" in feats_to_add:
        # Open-interest LEVEL is huge, non-stationary, and venue-scaled — unusable
        # raw and impossible to pool across venues. Convert to relative change over
        # one lookback window: stationary, venue-agnostic, and it's the *change* in
        # OI (new positioning vs unwinding) that carries signal, not the level.
        # First window has no prior reference → neutral 0.0 (no change).
        oi_raw = _require_col("open_interest", "oi")
        # Relative change over a ~30s window (load_features has no time_steps in
        # scope; tie it to wall-clock via time_step_ms instead).
        w = max(1, int(30000 / time_step_ms))
        oi_rel = np.zeros_like(oi_raw)
        if oi_raw.shape[0] > w:
            oi_rel[w:] = oi_raw[w:] / (oi_raw[:-w] + eps) - 1.0
        channels.append(repeat_scalar_feature(_ch(_rel(oi_rel)), levels))

    if "mark" in feats_to_add:
        # Mark vs mid = perp basis (rich/cheap to its index). Mid-relative like
        # microprice; sign encodes premium (+) vs discount (-).
        mark = _require_col("mark_price", "mark")
        mark_rel = mark / (mid + eps) - 1.0
        channels.append(repeat_scalar_feature(_ch(_rel(mark_rel)), levels))

    # ── Trade-flow (order-flow) signals from the trade tape ──────────────────
    # Aggregated from the sibling trades CSV ({venue}_{sym}_trades_{date}.csv),
    # summed over a trailing wall-clock window for each LOB row. Unlike the book,
    # the tape carries *executed* aggressor flow — the highest-value short-horizon
    # signal. Window is right-closed (t-W, t]; vectorised via prefix sums +
    # searchsorted on the (sorted) trade timestamps, so it's O(n log n), not a
    # Python loop. Requested-but-missing tape is a HARD ERROR (same rationale as
    # the perp-aux columns: every pooled file must yield identical channel count).
    trade_feats = {"trade_imb", "trade_vol", "trade_vwap"}
    if trade_feats & feats_to_add:
        if "timestamp" not in df.columns:
            raise ValueError(
                f"Trade-flow features requested but '{path}' has no 'timestamp' "
                "column to align the trade tape against."
            )
        p = Path(path)
        stem_parts = p.stem.rsplit("_", 1)  # ['{venue}_{sym}', '{date}']
        if len(stem_parts) != 2:
            raise ValueError(
                f"Cannot derive trades-tape path from '{path}': expected a "
                "'{venue}_{sym}_{date}.csv' name."
            )
        trades_path = p.with_name(f"{stem_parts[0]}_trades_{stem_parts[1]}{p.suffix}")
        if not trades_path.is_file():
            raise ValueError(
                f"Trade-flow feature requested but trade tape not found: "
                f"{trades_path}. Use recordings that carry a trades CSV, or drop "
                "trade_imb/trade_vol/trade_vwap from --features."
            )
        tdf = pd.read_csv(trades_path)
        for col in ("timestamp", "px", "sz", "side"):
            if col not in tdf.columns:
                raise ValueError(
                    f"Trade tape '{trades_path}' missing required column '{col}'."
                )
        clock_col = "timestamp"
        delay = None
        if trade_clock == "event":
            # The recorder stamps a trade with its own write time. Where the tape
            # was polled (Binance: one REST call a second), that stamp is up to a
            # poll interval late and trades arrive in lumps. Re-time each trade to
            # the exchange's trade time plus a stated feed delay, which is when a
            # streamed tape would have delivered it. This is an emulation: it is
            # free of look-ahead only if the delay is at least the real latency.
            if trade_delay_ms is None or str(trade_delay_ms).strip() == "":
                raise ValueError(
                    "trade_clock='event' needs --trade-delay-ms (the feed delay to add "
                    "to the exchange trade time); there is no default."
                )
            # None here means a per-venue list that leaves this file's venue out:
            # that venue keeps the recorder's clock.
            delay = resolve_trade_delay(trade_delay_ms, path)
        if delay is not None:
            if delay < 0:
                raise ValueError("--trade-delay-ms must not be negative.")
            if "event_ts" not in tdf.columns:
                raise ValueError(
                    f"Trade tape '{trades_path}' has no 'event_ts' column; "
                    "trade_clock='event' cannot be used with it."
                )
            tdf["_arrival"] = tdf["event_ts"].astype(np.int64) + int(delay)
            clock_col = "_arrival"
        tdf = tdf.sort_values(clock_col, kind="mergesort").reset_index(drop=True)
        t_ts = tdf[clock_col].to_numpy(dtype=np.int64)
        t_sz = tdf["sz"].to_numpy(dtype=np.float64)
        t_px = tdf["px"].to_numpy(dtype=np.float64)
        is_buy = tdf["side"].to_numpy().astype(str) == "buy"
        buy_sz = np.where(is_buy, t_sz, 0.0)
        sell_sz = np.where(~is_buy, t_sz, 0.0)
        # Prefix sums (prepend 0 so a window is cum[hi] - cum[lo]).
        cum_buy = np.concatenate([[0.0], np.cumsum(buy_sz)])
        cum_sell = np.concatenate([[0.0], np.cumsum(sell_sz)])
        cum_vol = np.concatenate([[0.0], np.cumsum(t_sz)])
        cum_pxsz = np.concatenate([[0.0], np.cumsum(t_px * t_sz)])
        lob_ts = df["timestamp"].to_numpy(dtype=np.int64)
        W = max(1, int(trade_window_ms))
        hi = np.searchsorted(t_ts, lob_ts, side="right")
        lo = np.searchsorted(t_ts, lob_ts - W, side="right")
        buy_v = cum_buy[hi] - cum_buy[lo]
        sell_v = cum_sell[hi] - cum_sell[lo]
        tot_v = cum_vol[hi] - cum_vol[lo]
        pxsz_v = cum_pxsz[hi] - cum_pxsz[lo]
        if "trade_imb" in feats_to_add:
            # Signed order-flow imbalance ∈ [-1, 1]: +1 all aggressive buys.
            imb = ((buy_v - sell_v) / (buy_v + sell_v + eps)).astype(np.float32)
            channels.append(repeat_scalar_feature(imb, levels))
        if "trade_vol" in feats_to_add:
            # Total traded size in the window (intensity), log-compressed like book
            # volumes. Direction-agnostic magnitude.
            tvol = np.log1p(tot_v).astype(np.float32)
            channels.append(repeat_scalar_feature(tvol, levels))
        if "trade_vwap" in feats_to_add:
            # Taker VWAP deviation from mid (mid-relative, like microprice). Empty
            # windows → vwap == mid → 0 deviation. Sign encodes aggressor pressure.
            vwap = np.where(tot_v > 0, pxsz_v / (tot_v + eps), mid)
            vwap_rel = _rel(vwap / (mid + eps) - 1.0).astype(np.float32)
            channels.append(repeat_scalar_feature(vwap_rel, levels))

    feats = np.stack(channels, axis=1).astype(np.float32)
    # Labels are built from mid downstream. Hand it back as float32 in both modes
    # so the two scales share identical labels and differ in inputs only.
    mid = mid.astype(np.float32, copy=False)

    # Drop any rows with NaNs (from rolling features — mainly the vol_window
    # burn-in at the start of the file; ema/rsi are recursive so don't drop).
    mask = np.all(np.isfinite(feats), axis=(1, 2)) & np.isfinite(mid)
    n_before = feats.shape[0]
    feats = feats[mask]
    mid = mid[mask]
    dropped = n_before - feats.shape[0]
    if dropped > 0:
        # Silent here would hide the fact that the effective dataset is
        # ~vol_window rows shorter per CSV than the input row count suggests.
        print(f"load_features: dropped {dropped} rows from rolling-feature warmup ({path})")
    return feats, mid


def load_multi_features(
    csvs: List[str],
    levels: int,
    time_step_ms: int,
    trim_stale_seconds: int,
    price_norm: str,
    volume_norm: str,
    kalman: bool,
    kalman_q: float,
    kalman_r: float,
    features: List[str],
    vol_window: int,
    ema_span: int,
    rsi_period: int,
    train_frac: float = 1.0,
    trade_window_ms: int = 1000,
    feature_scale: str = "raw",
    trade_clock: str = "local",
    trade_delay_ms=None,
):
    items = []
    for path in csvs:
        feats, mid = load_features(
            path,
            levels,
            time_step_ms,
            trim_stale_seconds,
            price_norm,
            volume_norm,
            kalman,
            kalman_q,
            kalman_r,
            features,
            vol_window,
            ema_span,
            rsi_period,
            train_frac=train_frac,
            trade_window_ms=trade_window_ms,
            feature_scale=feature_scale,
            trade_clock=trade_clock,
            trade_delay_ms=trade_delay_ms,
        )
        items.append((feats, mid))
    return items


class LOBDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        mid: np.ndarray,
        time_steps: int,
        horizon_steps: int,
        deadband_bp: float,
    ):
        self.features = features
        self.mid = mid
        self.time_steps = time_steps
        self.horizon_steps = horizon_steps
        self.deadband_bp = deadband_bp
        self.max_idx = len(features) - time_steps - horizon_steps + 1
        if self.max_idx <= 0:
            raise ValueError("Not enough data for the requested window/horizon.")

    def __len__(self) -> int:
        return self.max_idx

    def __getitem__(self, idx: int):
        x = self.features[idx : idx + self.time_steps]
        t = idx + self.time_steps - 1
        future = t + self.horizon_steps
        mid_now = self.mid[t]
        mid_future = self.mid[future]
        delta_bp = (mid_future - mid_now) / mid_now * 1e4
        if delta_bp > self.deadband_bp:
            y = 2
        elif delta_bp < -self.deadband_bp:
            y = 0
        else:
            y = 1
        # Also return the realized bp move so the eval loop can compute a
        # fee-aware cost_epnl. Training ignores it (unpacks as _). Keeping it on
        # the dataset guarantees it stays aligned with the label, whatever the
        # split/shuffle does downstream.
        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(delta_bp, dtype=torch.float32),
        )


class CNNLSTM(nn.Module):
    def __init__(self, levels: int, time_steps: int, in_channels: int):
        super().__init__()
        self.levels = levels
        self.time_steps = time_steps
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C=4, L)
        b, t, c, l = x.shape
        x = x.reshape(b * t, c, l)
        x = self.cnn(x).squeeze(-1)
        x = x.reshape(b, t, -1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.head(out)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    conf = np.zeros((3, 3), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        conf[yt, yp] += 1
    acc = np.trace(conf) / max(1, conf.sum())
    f1s = []
    for k in range(3):
        tp = conf[k, k]
        fp = conf[:, k].sum() - tp
        fn = conf[k, :].sum() - tp
        denom = (2 * tp + fp + fn)
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    return acc, macro_f1, conf


def compute_trade_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    realized_bp: np.ndarray | None = None,
    fee_bp: float = 0.0,
):
    # Classes: 0=down, 1=flat, 2=up.
    #
    # Trade-bucket definitions (so logs aren't ambiguous):
    #   trade   : pred is directional (pred != 1)
    #   win     : trade AND pred == true direction              (directional match)
    #   loss    : trade AND pred and truth disagree on direction (up vs down)
    #   neutral : trade AND truth is flat                       (draw, neither win nor loss)
    # win + loss + neutral == total_trades. So win_rate + loss_rate < 1 in general
    # because the difference is "neutrals" — predicted directional, market went flat.
    # That's the right definition for a horizon-mid-move classifier: hitting flat
    # truth is neither correct (you'd have lost the spread) nor wrong (no big move
    # against you). The cost-aware paper bot in the Lab models the cost cleanly.
    pred_trade = (y_pred != 1)
    true_trade = (y_true != 1)
    wins = np.sum((y_pred == y_true) & pred_trade)
    losses = np.sum(
        (y_pred == 0) & (y_true == 2)
    ) + np.sum((y_pred == 2) & (y_true == 0))
    neutral = np.sum(pred_trade & (y_true == 1))
    no_trade = np.sum(~pred_trade)
    total_trades = np.sum(pred_trade)
    win_rate = wins / total_trades if total_trades else 0.0
    loss_rate = losses / total_trades if total_trades else 0.0
    # wl_ratio = inf when there were no losses — usually that means the model
    # almost never traded (and got lucky), not that the strategy is unbeatable.
    # Always read it alongside `trade_rate`: high wl with trade_rate ≪ 1% is
    # noise, not edge.
    wl_ratio = (wins / losses) if losses else float("inf")
    trade_rate = total_trades / len(y_true) if len(y_true) else 0.0
    epnl = trade_rate * (win_rate - loss_rate)

    # Fee-aware expected PnL in *bp per opportunity* (mean over ALL samples, not
    # just trades). Unlike `epnl` (a unitless win/loss proxy), this uses the
    # realized horizon move and charges fee_bp on every directional trade — so
    # neutrals (predicted directional, market went flat) correctly show up as a
    # -fee_bp drag, and overtrading is penalized. Requires realized_bp; NaN
    # otherwise so it's never silently treated as 0 in selection.
    if realized_bp is not None and len(y_true):
        direction = np.where(y_pred == 2, 1.0, np.where(y_pred == 0, -1.0, 0.0))
        traded = direction != 0.0
        gross_bp = direction * realized_bp
        net_bp = gross_bp - traded.astype(np.float32) * fee_bp
        cost_epnl = float(net_bp.mean())
        pnl_bp_gross = float(gross_bp.mean())
    else:
        cost_epnl = float("nan")
        pnl_bp_gross = float("nan")
    return {
        "wins": int(wins),
        "losses": int(losses),
        "neutral": int(neutral),
        "no_trade": int(no_trade),
        "total_trades": int(total_trades),
        "win_rate": float(win_rate),
        "loss_rate": float(loss_rate),
        "wl_ratio": float(wl_ratio),
        "trade_rate": float(trade_rate),
        "epnl": float(epnl),
        "cost_epnl": cost_epnl,
        "pnl_bp": pnl_bp_gross,
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    feature_list = [f.strip() for f in args.features.split(",")]
    swap_pairs, swap_negate_pairs, negate_channels, complement_channels = build_flip_spec(
        feature_list, args.flip_spec
    )
    if args.augment and not args.sweep_summary:
        print(
            f"bid-ask flip augmentation enabled ({args.flip_spec})  "
            f"swap={swap_pairs}  swap_negate={swap_negate_pairs}  "
            f"negate_ch={negate_channels}  complement_ch={complement_channels}"
        )
    if args.trade_clock == "event" and not args.trade_delay_ms:
        raise ValueError("--trade-clock event needs --trade-delay-ms; there is no default.")
    feature_kw = dict(
        feature_scale=args.feature_scale,
        trade_clock=args.trade_clock,
        trade_delay_ms=args.trade_delay_ms,
    )
    if not args.sweep_summary and (args.feature_scale != "raw" or args.trade_clock != "local"):
        print(
            f"feature pipeline: scale={args.feature_scale}  trade_clock={args.trade_clock}"
            f"  trade_delay_ms={args.trade_delay_ms}"
        )
    if args.train_csvs:
        csvs = [c.strip() for c in args.train_csvs.split(",") if c.strip()]
        if not csvs:
            raise ValueError("--train-csvs provided but empty.")
        train_items = load_multi_features(
            csvs,
            args.levels,
            args.time_step_ms,
            args.trim_stale_seconds,
            args.price_norm,
            args.volume_norm,
            args.kalman,
            args.kalman_q,
            args.kalman_r,
            feature_list,
            args.vol_window,
            args.ema_span,
            args.rsi_period,
            train_frac=args.train_frac,
            trade_window_ms=args.trade_window_ms, **feature_kw,
        )
        in_channels = train_items[0][0].shape[1]
    else:
        if not args.csv:
            raise ValueError("Provide --csv or --train-csvs.")
        single = load_features(
            args.csv,
            args.levels,
            args.time_step_ms,
            args.trim_stale_seconds,
            args.price_norm,
            args.volume_norm,
            args.kalman,
            args.kalman_q,
            args.kalman_r,
            feature_list,
            args.vol_window,
            args.ema_span,
            args.rsi_period,
            train_frac=args.train_frac,
            trade_window_ms=args.trade_window_ms, **feature_kw,
        )
        train_items = [single]
        in_channels = single[0].shape[1]

    # Optional forward (date-based) validation holdout. Loaded with the same
    # feature pipeline as the training CSVs so channels line up.
    val_items = None
    if args.val_csvs:
        if not args.train_csvs:
            raise ValueError("--val-csvs requires --train-csvs (pooled mode).")
        val_csvs = [c.strip() for c in args.val_csvs.split(",") if c.strip()]
        if not val_csvs:
            raise ValueError("--val-csvs provided but empty.")
        val_items = load_multi_features(
            val_csvs,
            args.levels,
            args.time_step_ms,
            args.trim_stale_seconds,
            args.price_norm,
            args.volume_norm,
            args.kalman,
            args.kalman_q,
            args.kalman_r,
            feature_list,
            args.vol_window,
            args.ema_span,
            args.rsi_period,
            train_frac=1.0,
            trade_window_ms=args.trade_window_ms, **feature_kw,
        )
        if val_items[0][0].shape[1] != in_channels:
            raise ValueError(
                f"--val-csvs channel count ({val_items[0][0].shape[1]}) != "
                f"--train-csvs ({in_channels}). Check --features parity."
            )

    test_features = None
    test_mid = None
    if args.test_csvs and args.test_csv:
        raise ValueError("Use --test-csvs or --test-csv, not both.")
    if args.test_csvs:
        csvs = [c.strip() for c in args.test_csvs.split(",") if c.strip()]
        if not csvs:
            raise ValueError("--test-csvs provided but empty.")
        feats_list = []
        mid_list = []
        for path in csvs:
            feats, mid = load_features(
                path,
                args.levels,
                args.time_step_ms,
                args.trim_stale_seconds,
                args.price_norm,
                args.volume_norm,
                args.kalman,
                args.kalman_q,
                args.kalman_r,
                feature_list,
                args.vol_window,
                args.ema_span,
                args.rsi_period,
                train_frac=args.train_frac,
                trade_window_ms=args.trade_window_ms, **feature_kw,
            )
            if args.train_csvs:
                split_idx = int(len(mid) * args.train_frac)
                feats = feats[split_idx:]
                mid = mid[split_idx:]
                if not args.sweep_summary:
                    print(
                        f"test split: using last {1.0-args.train_frac:.0%} "
                        f"({len(mid)} samples) from {path}"
                    )
            feats_list.append(feats)
            mid_list.append(mid)
        test_features = np.concatenate(feats_list, axis=0)
        test_mid = np.concatenate(mid_list, axis=0)
    elif args.test_csv:
        test_features, test_mid = load_features(
            args.test_csv,
            args.levels,
            args.time_step_ms,
            args.trim_stale_seconds,
            args.price_norm,
            args.volume_norm,
            args.kalman,
            args.kalman_q,
            args.kalman_r,
            feature_list,
            args.vol_window,
            args.ema_span,
            args.rsi_period,
            train_frac=args.train_frac,
            trade_window_ms=args.trade_window_ms, **feature_kw,
        )
        if args.train_csvs:
            split_idx = int(len(test_mid) * args.train_frac)
            test_features = test_features[split_idx:]
            test_mid = test_mid[split_idx:]
            if not args.sweep_summary:
                print(
                    f"test split: using last {1.0-args.train_frac:.0%} "
                    f"({len(test_mid)} samples) from {args.test_csv}"
                )


    def parse_horizons():
        if not args.horizon_sweep:
            return [args.horizon_ms]
        vals = [int(x.strip()) for x in args.horizon_sweep.split(",") if x.strip()]
        return vals if vals else [args.horizon_ms]

    horizons = parse_horizons()

    for horizon_ms in horizons:
        if horizon_ms % args.time_step_ms != 0:
            raise ValueError("--horizon-ms must be multiple of --time-step-ms")
        horizon_steps = horizon_ms // args.time_step_ms

        if args.auto_deadband:
            if args.target_flat <= 0:
                total_counts = np.zeros(3, dtype=np.int64)
                for feats, mid in train_items:
                    split_idx = int(len(mid) * args.train_frac)
                    val_mid = mid[split_idx:]
                    total_counts += label_counts(
                        val_mid, args.time_steps, horizon_steps, args.deadband_bp
                    )
                if total_counts.sum() == 0:
                    target_flat = 0.0
                else:
                    target_flat = total_counts[1] / total_counts.sum()
                print(f"auto deadband target_flat (val split): {target_flat:.4f}")
            else:
                target_flat = args.target_flat
            pooled_mid = np.concatenate([m for _, m in train_items], axis=0)
            chosen = choose_deadband(
                pooled_mid,
                args.time_steps,
                horizon_steps,
                target_flat,
                args.deadband_min,
                args.deadband_max,
                args.deadband_steps,
            )
            print(f"auto deadband selected: {chosen:.4f} bp")
            deadband = chosen
        else:
            deadband = args.deadband_bp

        if not args.sweep_summary:
            print(f"=== horizon_ms={horizon_ms} deadband_bp={deadband:.4f} ===")

        if args.train_csvs and args.cv_folds > 1:
            raise ValueError("--cv-folds > 1 not supported with --train-csvs.")

        if args.train_csvs:
            train_datasets = []
            val_datasets = []
            train_counts = np.zeros(3, dtype=np.int64)
            val_counts = np.zeros(3, dtype=np.int64)
            if val_items is not None:
                # Forward holdout: train on ALL train rows, validate on the
                # separate --val-csvs. No per-file %% split → train and val never
                # overlap in time, so no cross-venue temporal-overlap leakage.
                for feats, mid in train_items:
                    if len(mid) > (args.time_steps + horizon_steps):
                        train_datasets.append(
                            LOBDataset(feats, mid, args.time_steps, horizon_steps, deadband)
                        )
                        train_counts += label_counts(
                            mid, args.time_steps, horizon_steps, deadband
                        )
                for feats, mid in val_items:
                    if len(mid) > (args.time_steps + horizon_steps):
                        val_datasets.append(
                            LOBDataset(feats, mid, args.time_steps, horizon_steps, deadband)
                        )
                        val_counts += label_counts(
                            mid, args.time_steps, horizon_steps, deadband
                        )
            else:
                for feats, mid in train_items:
                    split_idx = int(len(mid) * args.train_frac)
                    train_feats = feats[:split_idx]
                    train_mid = mid[:split_idx]
                    val_feats = feats[split_idx:]
                    val_mid = mid[split_idx:]
                    if len(train_mid) > (args.time_steps + horizon_steps):
                        train_datasets.append(
                            LOBDataset(
                                train_feats, train_mid, args.time_steps, horizon_steps, deadband
                            )
                        )
                        train_counts += label_counts(
                            train_mid, args.time_steps, horizon_steps, deadband
                        )
                    if len(val_mid) > (args.time_steps + horizon_steps):
                        val_datasets.append(
                            LOBDataset(
                                val_feats, val_mid, args.time_steps, horizon_steps, deadband
                            )
                        )
                        val_counts += label_counts(
                            val_mid, args.time_steps, horizon_steps, deadband
                        )
            if not train_datasets or not val_datasets:
                raise ValueError("Not enough data after split for pooled training.")
            train_ds = torch.utils.data.ConcatDataset(train_datasets)
            val_ds = torch.utils.data.ConcatDataset(val_datasets)
            fold_bounds = [(0, 0)]
        else:
            dataset = LOBDataset(
                train_items[0][0], train_items[0][1], args.time_steps, horizon_steps, deadband
            )

            n = len(dataset)
            if args.cv_folds <= 1:
                fold_bounds = [(int(n * args.train_frac), n)]
            else:
                # Expanding-window time-series CV. We chop the dataset into
                # `cv_folds` chronological slices; fold k validates on slice k
                # after training on everything before it (slices [0..k-1]).
                # The first slice can't be a validation set (no training data
                # before it), so we produce `cv_folds - 1` actual folds — print
                # that clearly so logs don't claim 5 folds when 4 ran.
                fold_bounds = []
                fold_size = n // args.cv_folds
                for i in range(1, args.cv_folds + 1):
                    val_start = fold_size * (i - 1)
                    val_end = fold_size * i if i < args.cv_folds else n
                    if val_start == 0:
                        continue
                    fold_bounds.append((val_start, val_end))
                if not args.sweep_summary:
                    print(
                        f"cv: --cv-folds={args.cv_folds} → running "
                        f"{len(fold_bounds)} folds (first slice has no train data)"
                    )

        agg = []
        best_state_global = None
        best_metrics_global = None

        for fold_idx, (val_start, val_end) in enumerate(fold_bounds, start=1):
            if args.train_csvs:
                # pooled datasets already constructed
                pass
            else:
                # Purge gap: a train window whose start index is within
                # (time_steps + horizon_steps) of val_start would read rows that
                # belong to the validation block (its sequence and/or its label
                # horizon straddle the boundary), leaking val data into training.
                # Drop that many windows before the cut.
                purge = args.time_steps + horizon_steps
                train_end = max(0, val_start - purge)
                if train_end <= 0:
                    raise ValueError(
                        f"Purge gap ({purge}) leaves no training windows before "
                        f"val_start={val_start}. Reduce --time-steps/--horizon-ms "
                        "or use more data / fewer cv folds."
                    )
                train_ds = Subset(dataset, list(range(0, train_end)))
                val_ds = Subset(dataset, list(range(val_start, val_end)))

            # Train loader shuffles: with pooled multi-venue data, sequential
            # batches would feed whole venue blocks in concat order, so end-of-
            # epoch gradients see only the last venue (recency bias toward it).
            # Shuffling mixes venues within every batch. It does NOT leak across
            # the train/val boundary — that's handled by the per-file split
            # (pooled) and the purge gap (single-file CV) above; within-set
            # window overlap is harmless to validation.
            train_loader = DataLoader(
                train_ds, batch_size=args.batch_size, shuffle=True
            )
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

            # Class distribution on train/val. Note: these are *class* fractions
            # (per-label proportions over the up/flat/down classes), NOT the
            # `args.train_frac` split. Named distinctly so the two don't get
            # confused — the earlier code shadowed `train_frac` which was
            # fragile.
            if args.train_csvs:
                train_class_frac = train_counts / max(1, train_counts.sum())
                val_class_frac = val_counts / max(1, val_counts.sum())
                majority = int(np.argmax(train_counts)) if train_counts.sum() else 1
                majority_acc = (
                    float(val_counts[majority] / val_counts.sum())
                    if val_counts.sum() else 0.0
                )
            else:
                y_train = np.array([dataset[i][1].item() for i in range(val_start)])
                y_val = np.array(
                    [dataset[i][1].item() for i in range(val_start, val_end)]
                )
                train_counts = np.bincount(y_train, minlength=3)
                val_counts = np.bincount(y_val, minlength=3)
                train_class_frac = train_counts / max(1, train_counts.sum())
                val_class_frac = val_counts / max(1, val_counts.sum())
                majority = int(np.argmax(train_counts)) if train_counts.sum() else 1
                majority_acc = (
                    float((y_val == majority).mean()) if y_val.size else 0.0
                )
            if not args.sweep_summary:
                print(f"-- fold {fold_idx}/{len(fold_bounds)} --")
                print("train class counts:", train_counts, "fractions:", train_class_frac)
                print("val class counts:", val_counts, "fractions:", val_class_frac)
                print(f"majority_class={majority} baseline_acc={majority_acc:.4f}")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = CNNLSTM(
                args.levels, args.time_steps, in_channels
            ).to(device)

            # Class weights from training labels.
            if args.train_csvs:
                counts = train_counts.astype(np.float32)
            else:
                counts = np.bincount(y_train, minlength=3).astype(np.float32)
            if args.class_weights == "none":
                weights = None
            else:
                inv = counts.sum() / np.maximum(counts, 1.0)
                if args.class_weights == "sqrt_inv":
                    inv = np.sqrt(inv)
                weights = torch.tensor(inv, dtype=torch.float32, device=device)

            criterion = nn.CrossEntropyLoss(weight=weights)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            if args.prior_init:
                prior = counts / counts.sum()
                log_prior = np.log(prior + 1e-10).astype(np.float32)
                with torch.no_grad():
                    model.head[-1].bias.copy_(
                        torch.tensor(log_prior, device=device)
                    )
                if not args.sweep_summary:
                    print(f"prior init: log_prior={log_prior.round(3)}")

            # -inf, NOT the -1.0 rejection sentinel used below for epochs under
            # min_trades_frac. Sharing that value made -1.0 an absolute selection
            # threshold: a run whose metric never rose above it selected nothing,
            # incremented no_improve every epoch, and stopped after exactly
            # --early-stop epochs while leaving best_state=None — after which
            # tau_sweep.py silently fell back to last-epoch weights. That is what
            # happened to the 120s/25bp cell on 2026-08-06 (scores -2.53..-1.55).
            best_score = float("-inf")
            best_epoch = 0
            best_metrics = None
            best_state = None
            no_improve = 0
            start_epoch = 1

            if args.resume_ckpt:
                ckpt = torch.load(
                    args.resume_ckpt,
                    map_location=device,
                    weights_only=False,
                )
                diffs = config_mismatches(ckpt.get("config"), args)
                if diffs:
                    raise ValueError(
                        "--resume-ckpt was trained with a different input pipeline: "
                        + "; ".join(diffs)
                    )
                model.load_state_dict(ckpt["model"])
                optimizer.load_state_dict(ckpt["optimizer"])
                best_score = ckpt["best_score"]
                # Checkpoints written before the -inf fix store -1.0 as the
                # "nothing selected yet" value; loading it verbatim would
                # reinstate the absolute -1.0 selection threshold on resume.
                if best_score == -1.0 and ckpt.get("best_metrics") is None:
                    best_score = float("-inf")
                best_epoch = ckpt["best_epoch"]
                best_metrics = ckpt["best_metrics"]
                best_state = ckpt["best_state"]
                no_improve = ckpt["no_improve"]
                start_epoch = ckpt["epoch"] + 1
                if not args.sweep_summary:
                    print(
                        f"resumed from {args.resume_ckpt}  "
                        f"epoch={ckpt['epoch']}  best_score={best_score:.4f}  no_improve={no_improve}"
                    )

            for epoch in range(start_epoch, args.epochs + 1):
                model.train()
                total_loss = 0.0
                for batch_idx, (x, y, _) in enumerate(train_loader, start=1):
                    x = x.to(device)
                    y = y.to(device)
                    if args.augment:
                        x, y = bid_ask_flip_batch(
                            x, y, swap_pairs, swap_negate_pairs, negate_channels,
                            complement_channels,
                        )
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * x.size(0)
                    if args.progress and (
                        batch_idx % args.progress_every == 0
                        or batch_idx == len(train_loader)
                    ):
                        render_progress_bar(
                            epoch, batch_idx, len(train_loader), loss.item()
                        )
                avg_loss = total_loss / max(1, len(train_ds))
                if args.progress:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                model.eval()
                ys = []
                ps = []
                ds = []
                with torch.no_grad():
                    for x, y, d in val_loader:
                        x = x.to(device)
                        logits = model(x)
                        preds = torch.argmax(logits, dim=1).cpu().numpy()
                        ys.append(y.numpy())
                        ps.append(preds)
                        ds.append(d.numpy())
                if ys:
                    y_true = np.concatenate(ys)
                    y_pred = np.concatenate(ps)
                    realized_bp = np.concatenate(ds)
                    acc, macro_f1, conf = compute_metrics(y_true, y_pred)
                    trade = compute_trade_metrics(
                        y_true, y_pred, realized_bp=realized_bp, fee_bp=args.fee_bp
                    )
                else:
                    acc, macro_f1, conf = 0.0, 0.0, np.zeros((3, 3), dtype=np.int64)
                    trade = {
                        "wins": 0,
                        "losses": 0,
                        "neutral": 0,
                        "no_trade": 0,
                        "total_trades": 0,
                        "win_rate": 0.0,
                        "loss_rate": 0.0,
                        "wl_ratio": float("inf"),
                        "trade_rate": 0.0,
                        "epnl": 0.0,
                        "cost_epnl": float("nan"),
                        "pnl_bp": float("nan"),
                    }

                trade_rate = trade.get("trade_rate", 0.0)
                below_min_trades = (
                    args.min_trades_frac > 0.0
                    and trade_rate < args.min_trades_frac
                )
                # -inf so a rejected epoch can never win, not even against the
                # initial best_score (which is also -inf): -inf > -inf is False.
                # A finite sentinel here would be selectable once the initializer
                # became -inf.
                effective_score = float("-inf") if below_min_trades else trade[args.early_stop_metric]

                if not args.sweep_summary:
                    print(
                        f"epoch={epoch} loss={avg_loss:.4f} "
                        f"val_acc={acc:.4f} val_f1={macro_f1:.4f}"
                    )
                    conf_df = pd.DataFrame(
                        conf,
                        index=["AD", "AF", "AU"],
                        columns=["PD", "PF", "PU"],
                    )
                    print("confusion (rows=actual, cols=pred):")
                    print(conf_df.to_string())
                    print(
                        "trades:",
                        f"total={trade['total_trades']} wins={trade['wins']} "
                        f"losses={trade['losses']} wl={trade['wl_ratio']:.2f} "
                        f"neutral={trade['neutral']} no_trade={trade['no_trade']} "
                        f"win_rate={trade['win_rate']:.4f} loss_rate={trade['loss_rate']:.4f} "
                        f"trade_rate={trade_rate:.4f} epnl={trade['epnl']:.4f} "
                        f"cost_epnl={trade['cost_epnl']:.4f}bp pnl_gross={trade['pnl_bp']:.4f}bp",
                    )
                    if below_min_trades:
                        print(
                            f"[warn] trade_rate {trade_rate:.4f} below min_trades_frac "
                            f"{args.min_trades_frac:.4f}; {args.early_stop_metric} ignored for selection"
                        )

                if effective_score > best_score + args.min_delta:
                    best_score = effective_score
                    best_epoch = epoch
                    best_metrics = {
                        "acc": acc,
                        "f1": macro_f1,
                        "win_rate": trade["win_rate"],
                        "loss_rate": trade["loss_rate"],
                        "epnl": trade["epnl"],
                        "cost_epnl": trade["cost_epnl"],
                        "pnl_bp": trade["pnl_bp"],
                        "trades": trade["total_trades"],
                        "no_trade": trade["no_trade"],
                    }
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if args.early_stop > 0 and no_improve >= args.early_stop:
                        if not args.sweep_summary:
                            print(
                                f"early stopping: no {args.early_stop_metric} improvement for {args.early_stop} epochs"
                            )
                        break

                if args.save_ckpt:
                    torch.save(
                        {
                            "epoch": epoch,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "best_score": best_score,
                            "best_epoch": best_epoch,
                            "best_metrics": best_metrics,
                            "best_state": best_state,
                            "no_improve": no_improve,
                            # How the inputs were built. Evaluation refuses a
                            # checkpoint whose config disagrees with its own
                            # arguments (tools/tau_sweep.py).
                            "config": run_config(args),
                        },
                        args.save_ckpt,
                    )

            if best_metrics is not None:
                best_metrics["best_epoch"] = best_epoch
                agg.append(best_metrics)
                if len(fold_bounds) == 1:
                    best_state_global = best_state
                    best_metrics_global = best_metrics

        if args.sweep_summary and agg:
            avg_win = sum(a["win_rate"] for a in agg) / len(agg)
            avg_loss = sum(a["loss_rate"] for a in agg) / len(agg)
            avg_epnl = sum(a["epnl"] for a in agg) / len(agg)
            avg_acc = sum(a["acc"] for a in agg) / len(agg)
            avg_f1 = sum(a["f1"] for a in agg) / len(agg)
            avg_trades = sum(a["trades"] for a in agg) / len(agg)
            avg_no = sum(a["no_trade"] for a in agg) / len(agg)
            print(
                f"horizon_ms={horizon_ms} deadband_bp={deadband:.4f} "
                f"cv_folds={len(agg)} "
                f"win_rate={avg_win:.4f} loss_rate={avg_loss:.4f} epnl={avg_epnl:.4f} "
                f"val_acc={avg_acc:.4f} val_f1={avg_f1:.4f} "
                f"trades={avg_trades:.1f} no_trade={avg_no:.1f}"
            )
        elif test_features is not None and test_mid is not None:
            state = best_state_global or best_state
            if state is not None:
                model.load_state_dict(state)
            model.to(device)
            test_dataset = LOBDataset(
                test_features, test_mid, args.time_steps, horizon_steps, deadband
            )
            test_loader = DataLoader(
                test_dataset, batch_size=args.batch_size, shuffle=False
            )
            ys = []
            ps = []
            ds = []
            with torch.no_grad():
                for x, y, d in test_loader:
                    x = x.to(device)
                    logits = model(x)
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    ys.append(y.numpy())
                    ps.append(preds)
                    ds.append(d.numpy())
            y_true = np.concatenate(ys) if ys else np.array([])
            y_pred = np.concatenate(ps) if ps else np.array([])
            realized_bp = np.concatenate(ds) if ds else np.array([])
            if y_true.size:
                acc_t, f1_t, conf_t = compute_metrics(y_true, y_pred)
                trade_t = compute_trade_metrics(
                    y_true, y_pred, realized_bp=realized_bp, fee_bp=args.fee_bp
                )
                print("test confusion (rows=actual, cols=pred):")
                conf_df = pd.DataFrame(
                    conf_t,
                    index=["AD", "AF", "AU"],
                    columns=["PD", "PF", "PU"],
                )
                print(conf_df.to_string())
                print(
                    "test trades:",
                    f"total={trade_t['total_trades']} wins={trade_t['wins']} "
                    f"losses={trade_t['losses']} wl={trade_t['wl_ratio']:.2f} "
                    f"neutral={trade_t['neutral']} no_trade={trade_t['no_trade']} "
                    f"win_rate={trade_t['win_rate']:.4f} "
                    f"loss_rate={trade_t['loss_rate']:.4f} "
                    f"trade_rate={trade_t['trade_rate']:.4f} "
                    f"epnl={trade_t['epnl']:.4f} "
                    f"cost_epnl={trade_t['cost_epnl']:.4f}bp "
                    f"pnl_gross={trade_t['pnl_bp']:.4f}bp",
                )


if __name__ == "__main__":
    main()
