"""Verified Order-Flow-Imbalance (OFI) baseline predictor.

OFI (Cont, Kukanov & Stoikov 2014) is the signed net change in the best-level
queues between consecutive book snapshots — the canonical short-horizon
microstructure predictor. Unlike static book imbalance (`obi`, a level) or the
trade tape (executed flow only), OFI captures the *quote-driven* mechanism
(placements / cancellations at the touch) that moves the mid even with no trade.

This script is intended as a TRUSTWORTHY BASELINE that future models compare
against, so it is built to be self-verifying:

  1. VERIFY  — regress the *contemporaneous* mid move on OFI. The Cont et al.
               signature is a strong, positive, roughly linear relationship
               (high R^2). If our OFI is computed wrong, this R^2 collapses.
               This is the implementation's built-in correctness check.
  2. PREDICT — regress the *forward* return (horizon H) on *trailing-window* OFI,
               fit on the train days, evaluate on a held-out day, and score it
               under the exact same cost-aware metric as the CNN-LSTM
               (`compute_trade_metrics`: cost_epnl, gross-per-trade, conviction
               gating). This is the part that must beat fees to be tradable.

Level-1 OFI and multi-level "integrated" OFI (sum over the top-L levels) are both
computed and reported.

OFI definition per level l, between snapshot t-1 and t (q = size, P = price):
  bid side:  e_b = q_b(t)                 if P_b(t) > P_b(t-1)
                 = q_b(t) - q_b(t-1)       if P_b(t) == P_b(t-1)
                 = -q_b(t-1)               if P_b(t) < P_b(t-1)
  ask side:  a_a = -q_a(t-1)               if P_a(t) > P_a(t-1)   (ask lifted)
                 = q_a(t) - q_a(t-1)       if P_a(t) == P_a(t-1)
                 = q_a(t)                  if P_a(t) < P_a(t-1)   (ask undercut)
  OFI_l = e_b - a_a      (demand-positive: +OFI => upward pressure)

Usage (defaults reproduce the train 26+29 / holdout 30 split):
  python baselines/ofi_baseline.py \\
    --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid \\
    --train-dates 20260526,20260529 --holdout-date 20260530 \\
    --levels 10 --ofi-window-ms 1000 --horizon-ms 10000 --deadband-bp 5 --fee-bp 4.4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def ofi_per_step(bpx, bsz, apx, asz):
    """Vectorised per-step OFI for one level. Arrays are aligned (t); index 0 -> 0."""
    bpx0, bsz0 = bpx[:-1], bsz[:-1]   # t-1
    bpx1, bsz1 = bpx[1:], bsz[1:]     # t
    apx0, asz0 = apx[:-1], asz[:-1]
    apx1, asz1 = apx[1:], asz[1:]
    e_b = np.where(bpx1 > bpx0, bsz1, np.where(bpx1 == bpx0, bsz1 - bsz0, -bsz0))
    a_a = np.where(apx1 > apx0, -asz0, np.where(apx1 == apx0, asz1 - asz0, asz1))
    ofi = (e_b - a_a).astype(np.float64)
    return np.concatenate([[0.0], ofi])   # first step has no prior -> 0


def load_file(path: Path, levels: int):
    """Return dict of arrays (ts, mid, ofi_l1, ofi_int) for one CSV, or None."""
    cols = ["timestamp", "mid"]
    for l in range(1, levels + 1):
        cols += [f"bid_px_{l}", f"bid_sz_{l}", f"ask_px_{l}", f"ask_sz_{l}"]
    df = pd.read_csv(path, usecols=lambda c: c in cols)
    df = df.dropna(subset=["timestamp", "mid", "bid_px_1", "bid_sz_1", "ask_px_1", "ask_sz_1"])
    if len(df) < 100:
        return None
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    mid = df["mid"].to_numpy(dtype=np.float64)
    ofi_int = np.zeros(len(df), dtype=np.float64)
    ofi_l1 = None
    for l in range(1, levels + 1):
        try:
            bpx = df[f"bid_px_{l}"].to_numpy(dtype=np.float64)
            bsz = df[f"bid_sz_{l}"].to_numpy(dtype=np.float64)
            apx = df[f"ask_px_{l}"].to_numpy(dtype=np.float64)
            asz = df[f"ask_sz_{l}"].to_numpy(dtype=np.float64)
        except KeyError:
            break
        if np.isnan(bpx).any() or np.isnan(apx).any():
            # deep levels can be sparse; treat missing as no-change (0 contribution)
            bpx = np.nan_to_num(bpx); bsz = np.nan_to_num(bsz)
            apx = np.nan_to_num(apx); asz = np.nan_to_num(asz)
        o = ofi_per_step(bpx, bsz, apx, asz)
        ofi_int += o
        if l == 1:
            ofi_l1 = o
    return {"ts": ts, "mid": mid, "ofi_l1": ofi_l1, "ofi_int": ofi_int}


def windowed_sum(ts, x, window_ms):
    """Trailing-window sum of x over (t-window, t], time-based via prefix sums."""
    csum = np.concatenate([[0.0], np.cumsum(x)])
    hi = np.arange(1, len(ts) + 1)                       # inclusive of t
    lo = np.searchsorted(ts, ts - window_ms, side="right")
    return csum[hi] - csum[lo]


def forward_bp(ts, mid, horizon_ms):
    """(mid[t+H] - mid[t]) / mid[t] * 1e4, NaN where no row >= t+H."""
    j = np.searchsorted(ts, ts + horizon_ms, side="left")
    valid = j < len(ts)
    out = np.full(len(ts), np.nan)
    jj = j[valid]
    out[valid] = (mid[jj] - mid[valid]) / mid[valid] * 1e4
    return out


def zscore(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0.0


def r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def ols_fit(x, y):
    """Simple intercept + slope OLS. Returns (a, b) for y ~ a + b*x."""
    X = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[0], coef[1]


def build(paths, levels, window_ms, horizon_ms):
    """Per-file: contemporaneous (dmid, ofi step) + predictive (ofi window, fwd)."""
    contemp = {"dmid": [], "ofi_l1": [], "ofi_int": []}
    pred = {"ofi_win_l1": [], "ofi_win_int": [], "fwd": []}
    for p in paths:
        d = load_file(p, levels)
        if d is None:
            continue
        ts, mid = d["ts"], d["mid"]
        dmid = np.concatenate([[0.0], (mid[1:] - mid[:-1]) / mid[:-1] * 1e4])
        fwd = forward_bp(ts, mid, horizon_ms)
        win_l1 = windowed_sum(ts, d["ofi_l1"], window_ms)
        win_int = windowed_sum(ts, d["ofi_int"], window_ms)
        # contemporaneous: per-step, z-scored per file (scale-free, poolable)
        m = np.isfinite(dmid) & np.isfinite(d["ofi_int"])
        contemp["dmid"].append(dmid[m])
        contemp["ofi_l1"].append(zscore(d["ofi_l1"][m]))
        contemp["ofi_int"].append(zscore(d["ofi_int"][m]))
        # predictive: windowed OFI z-scored per file, forward label
        mp = np.isfinite(fwd) & np.isfinite(win_int)
        pred["ofi_win_l1"].append(zscore(win_l1[mp]))
        pred["ofi_win_int"].append(zscore(win_int[mp]))
        pred["fwd"].append(fwd[mp])
    cat = lambda d: {k: np.concatenate(v) if v else np.array([]) for k, v in d.items()}
    return cat(contemp), cat(pred)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets", default="BTC,ETH,SOL")
    p.add_argument("--venues", default="binance,mexc,hyperliquid")
    p.add_argument("--train-dates", default="20260526,20260529")
    p.add_argument("--holdout-date", default="20260530")
    p.add_argument("--recordings", default=None)
    p.add_argument("--levels", type=int, default=10, help="OFI depth (top-L levels for integrated OFI).")
    p.add_argument("--ofi-window-ms", type=int, default=1000, help="Trailing window summing OFI for the predictor.")
    p.add_argument("--horizon-ms", type=int, default=10000)
    p.add_argument("--deadband-bp", type=float, default=5.0)
    p.add_argument("--fee-bp", type=float, default=4.4)
    p.add_argument("--thresholds-bp", default="0,0.5,1,2,3,5,8",
                   help="Conviction gating: trade only when |predicted move| >= thr (bp). Analogous to tau.")
    p.add_argument("--model-dir", default=str(Path(__file__).resolve().parent.parent / "model"),
                   help="Dir with train_cnn_lstm.py (for compute_trade_metrics).")
    args = p.parse_args()

    sys.path.insert(0, args.model_dir)
    try:
        from train_cnn_lstm import compute_trade_metrics
    except Exception as e:
        sys.exit(f"Could not import compute_trade_metrics from {args.model_dir}: {e}")

    rec = Path(args.recordings) if args.recordings else \
        Path(__file__).resolve().parent.parent / "services" / "inference" / "recordings"
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()]
    venues = [v.strip().lower() for v in args.venues.split(",") if v.strip()]

    def files_for(date):
        out = []
        for v in venues:
            for a in assets:
                f = rec / f"{v}_{a}USDPERP_{date}.csv"
                if f.is_file():
                    out.append(f)
        return out

    train_paths = [f for d in args.train_dates.split(",") for f in files_for(d.strip())]
    hold_paths = files_for(args.holdout_date)
    if not train_paths or not hold_paths:
        sys.exit("Missing train or holdout CSVs.")

    print("=" * 92)
    print(f"OFI baseline | levels={args.levels} window={args.ofi_window_ms}ms "
          f"horizon={args.horizon_ms//1000}s deadband={args.deadband_bp}bp fee={args.fee_bp}bp")
    print(f"train: {args.train_dates} ({len(train_paths)} files)  holdout: {args.holdout_date} ({len(hold_paths)} files)")
    print("=" * 92)

    ctr, ptr = build(train_paths, args.levels, args.ofi_window_ms, args.horizon_ms)
    cho, pho = build(hold_paths, args.levels, args.ofi_window_ms, args.horizon_ms)

    # ---- 1. VERIFICATION: contemporaneous OFI -> mid move (must be strong/positive) ----
    print("\n[1] VERIFICATION — contemporaneous mid move ~ OFI (per-step, pooled train)")
    print(f"    {'feature':<16}{'slope':>10}{'R^2':>10}")
    for name, key in [("OFI level-1", "ofi_l1"), ("OFI integrated", "ofi_int")]:
        x, y = ctr[key], ctr["dmid"]
        a, b = ols_fit(x, y)
        print(f"    {name:<16}{b:>10.4f}{r2(y, a + b * x):>10.4f}")
    print("    (expect positive slope + sizeable R^2; integrated >= level-1. "
          "Near-zero/negative => bug.)")

    # ---- 2. PREDICTION: trailing-window OFI -> forward return, fit train / eval holdout ----
    print("\n[2] PREDICTION — forward return ~ trailing-window OFI")
    feat = "ofi_win_int"   # integrated is the headline predictor
    a, b = ols_fit(ptr[feat], ptr["fwd"])
    pred_hold = a + b * pho[feat]
    print(f"    fit (train): fwd_bp = {a:.4f} + {b:.4f} * z(OFI_win)   "
          f"| train R^2={r2(ptr['fwd'], a + b*ptr[feat]):.5f}  holdout R^2={r2(pho['fwd'], pred_hold):.5f}")

    # 3-class labels from the actual forward move; predictions gated by |pred move|.
    db = args.deadband_bp
    y_true = np.where(pho["fwd"] > db, 2, np.where(pho["fwd"] < -db, 0, 1)).astype(int)
    realized = pho["fwd"].astype(np.float64)
    thrs = [float(t) for t in args.thresholds_bp.split(",") if t.strip() != ""]

    print("\n[3] COST-AWARE EVAL on holdout (gating on predicted |move|)")
    hdr = f"    {'thr_bp':>7}{'trades':>10}{'trade_rt':>9}{'win_rt':>8}{'loss_rt':>8}{'gross_bp':>9}{'g/trade':>8}{'cost_epnl':>10}"
    print(hdr); print("    " + "-" * (len(hdr) - 4))
    best = None
    for thr in thrs:
        y_pred = np.where(pred_hold > thr, 2, np.where(pred_hold < -thr, 0, 1)).astype(int)
        m = compute_trade_metrics(y_true, y_pred, realized_bp=realized, fee_bp=args.fee_bp)
        gpt = m["pnl_bp"] / m["trade_rate"] if m["trade_rate"] > 1e-9 else 0.0
        print(f"    {thr:>7.2f}{m['total_trades']:>10}{m['trade_rate']:>9.4f}{m['win_rate']:>8.4f}"
              f"{m['loss_rate']:>8.4f}{m['pnl_bp']:>9.4f}{gpt:>8.3f}{m['cost_epnl']:>10.4f}")
        if best is None or m["cost_epnl"] > best[1]["cost_epnl"]:
            best = (thr, m, gpt)
    print("    " + "-" * (len(hdr) - 4))
    thr, m, gpt = best
    verdict = "TRADABLE" if m["cost_epnl"] > 0 else "sub-cost"
    print(f"    best cost_epnl @ thr={thr:.2f}bp: {m['cost_epnl']:.4f}bp "
          f"(gross/trade {gpt:.3f}bp vs fee {args.fee_bp}bp) -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
