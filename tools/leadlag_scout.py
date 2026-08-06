"""Cross-venue lead-lag scout.

Cheap, read-only, CPU-only reconnaissance on the existing recordings: does one
venue's order book carry information about ANOTHER venue's future mid, beyond
what that venue's own book already tells you?

This is deliberately a scout, not a model. It answers "is there anything here
worth building a feature for?" in minutes, so we don't spend a training cycle
finding out. Three passes, cheapest first:

  1. LAG PROFILE  - cross-correlation of venue mid-returns across lags
                    -2s..+2s. A peak at a non-zero lag says one venue's price
                    moves first. Symmetric peak at 0 = the venues just move
                    together and there is nothing to exploit.
  2. INCREMENTAL  - the question that actually matters. Regress venue B's
                    FORWARD return on (a) B's own past return alone, then
                    (b) B's past + A's past. The delta in out-of-sample R2 is
                    the information A adds that B doesn't already have. A big
                    raw correlation with zero incremental R2 is worthless.
  3. OBI CROSS    - same incremental test using A's order-book imbalance
                    (top-N depth) instead of its return, since book pressure
                    can lead price.

CLOCK CAVEAT, and it is the whole ballgame for lead-lag: we align on
`timestamp` (the local receive clock), not `event_ts` (exchange-stamped,
different clocks per venue, unknown skew). One clock means the comparison is
internally consistent, but it CANNOT separate "venue A's price truly leads"
from "venue A's feed reaches this box sooner". A positive result here is a
reason to investigate, not a tradable claim. Any real lead-lag edge would also
have to survive being taken at the lagging venue, i.e. clear the same 4.4bp
fee that killed the standalone signal.

Usage:

    python tools/leadlag_scout.py --asset BTC --date 20260530
    python tools/leadlag_scout.py --asset BTC,ETH,SOL --date 20260530 --grid-ms 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_venue(path: Path, grid_ms: int, obi_levels: int, clock: str = "timestamp") -> pd.DataFrame:
    """Load one venue CSV down to [ts, mid, obi], snapped to a common grid.

    Only the columns we need are parsed — these files are ~600k rows x 89 cols
    and reading all of it would dominate the runtime.

    `clock` selects the alignment basis and it changes what the result MEANS:
      timestamp — local receive clock. One clock, but per-venue feed delay is
                  baked in, so a faster feed masquerades as price leadership.
      event_ts  — exchange-stamped. Removes feed delay, but each exchange has
                  its own clock, so any NTP skew between them shows up as a
                  constant lag offset. Neither is clean; agreement between the
                  two is the evidence.
    """
    cols = [clock, "mid", "snapshot_ok"]
    cols += [f"bid_sz_{i}" for i in range(1, obi_levels + 1)]
    cols += [f"ask_sz_{i}" for i in range(1, obi_levels + 1)]
    df = pd.read_csv(path, usecols=cols)

    df = df[(df["snapshot_ok"] == 1) & (df["mid"] > 0)]
    bid = df[[f"bid_sz_{i}" for i in range(1, obi_levels + 1)]].sum(axis=1)
    ask = df[[f"ask_sz_{i}" for i in range(1, obi_levels + 1)]].sum(axis=1)
    denom = (bid + ask).replace(0, np.nan)
    out = pd.DataFrame({
        "ts": (df[clock] // grid_ms) * grid_ms,
        "mid": df["mid"].astype("float64"),
        "obi": ((bid - ask) / denom).astype("float64"),
    })
    # Several snapshots can land in one grid bucket; keep the last (most recent
    # state as of that instant), which is what a live consumer would see.
    return out.groupby("ts", as_index=False).last()


def align(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Inner-join venues on the shared time grid — only instants where every
    venue has a fresh observation, so no venue is compared against stale data."""
    merged = None
    for venue, df in frames.items():
        d = df.rename(columns={"mid": f"mid_{venue}", "obi": f"obi_{venue}"})
        merged = d if merged is None else merged.merge(d, on="ts", how="inner")
    return merged.sort_values("ts").reset_index(drop=True)


def oos_r2(x: np.ndarray, y: np.ndarray, split: float = 0.7) -> float:
    """Out-of-sample R2 of an OLS fit of y on x (with intercept).

    In-sample R2 always rises when you add a regressor, so an in-sample delta
    would show 'information' even from pure noise. Fit on the first 70% by
    time, score on the last 30%.
    """
    n = len(y)
    k = int(n * split)
    if k < 100 or n - k < 100:
        return float("nan")
    X = np.column_stack([np.ones(k), x[:k]])
    beta, *_ = np.linalg.lstsq(X, y[:k], rcond=None)
    Xte = np.column_stack([np.ones(n - k), x[k:]])
    pred = Xte @ beta
    resid = y[k:] - pred
    denom = ((y[k:] - y[k:].mean()) ** 2).sum()
    return float(1.0 - (resid ** 2).sum() / denom) if denom > 0 else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--asset", default="BTC", help="Comma-list of bases, e.g. BTC,ETH,SOL")
    p.add_argument("--venues", default="binance,mexc,hyperliquid")
    p.add_argument("--date", default="20260530")
    p.add_argument("--recordings", default=None)
    p.add_argument("--grid-ms", type=int, default=100, help="Common time grid.")
    p.add_argument("--obi-levels", type=int, default=5)
    p.add_argument("--max-lag-ms", type=int, default=2000)
    p.add_argument("--past-ms", type=int, default=500, help="Lookback for the predictor return.")
    p.add_argument("--fwd-ms", type=int, default=1000, help="Forward horizon being predicted.")
    p.add_argument("--clock", default="timestamp", choices=["timestamp", "event_ts"],
                   help="Alignment clock. 'timestamp' = local receive (feed delay included, "
                        "so a faster feed looks like leadership); 'event_ts' = exchange-stamped "
                        "(removes feed delay, adds cross-exchange clock skew). Run BOTH.")
    args = p.parse_args()

    rec = Path(args.recordings) if args.recordings else \
        Path(__file__).resolve().parent.parent / "services" / "inference" / "recordings"
    venues = [v.strip().lower() for v in args.venues.split(",") if v.strip()]
    assets = [a.strip().upper() for a in args.asset.split(",") if a.strip()]

    step = args.grid_ms
    max_lag = args.max_lag_ms // step
    past = max(1, args.past_ms // step)
    fwd = max(1, args.fwd_ms // step)

    for asset in assets:
        frames = {}
        for v in venues:
            path = rec / f"{v}_{asset}USDPERP_{args.date}.csv"
            if not path.is_file():
                print(f"[skip] missing {path}", file=sys.stderr)
                continue
            frames[v] = load_venue(path, step, args.obi_levels, args.clock)
        if len(frames) < 2:
            print(f"[skip] {asset}: need >=2 venues", file=sys.stderr)
            continue

        m = align(frames)
        present = [v for v in venues if v in frames]
        print("=" * 92)
        print(f"{asset}  {args.date}   venues={present}   grid={step}ms   clock={args.clock}")
        print(f"aligned instants: {len(m):,}  "
              f"({(m['ts'].iloc[-1]-m['ts'].iloc[0])/3_600_000:.2f}h span)")
        print(f"predictor lookback={args.past_ms}ms   forward horizon={args.fwd_ms}ms")
        print("=" * 92)

        # log-returns per venue on the shared grid
        rets = {v: np.log(m[f"mid_{v}"].to_numpy()) for v in present}
        rets = {v: np.diff(lp, prepend=lp[0]) for v, lp in rets.items()}

        # ---- pass 1: lag profile -------------------------------------------
        print("\n[1] LAG PROFILE — corr(ret_A(t), ret_B(t+lag)); peak lag>0 means A leads B")
        print(f"{'pair':>26} {'peak lag':>10} {'peak corr':>10} {'corr @0':>10}")
        print("-" * 92)
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                ra, rb = rets[a], rets[b]
                best_lag, best_c, c0 = 0, 0.0, 0.0
                for lag in range(-max_lag, max_lag + 1):
                    if lag >= 0:
                        x, y = ra[:len(ra) - lag], rb[lag:]
                    else:
                        x, y = ra[-lag:], rb[:len(rb) + lag]
                    if len(x) < 1000:
                        continue
                    c = float(np.corrcoef(x, y)[0, 1])
                    if lag == 0:
                        c0 = c
                    if abs(c) > abs(best_c):
                        best_c, best_lag = c, lag
                print(f"{a+' -> '+b:>26} {best_lag*step:>8}ms {best_c:>10.4f} {c0:>10.4f}")

        # ---- pass 2 & 3: incremental predictive value ----------------------
        print(f"\n[2/3] INCREMENTAL OOS R² on each venue's forward {args.fwd_ms}ms return")
        print("      baseline = target venue's OWN past return + OWN obi (so the deltas below")
        print("      isolate cross-venue information, not the general usefulness of obi)")
        print(f"{'target':>13} {'source':>13} {'base R²':>10} {'+ret R²':>10} {'Δ ret':>9} {'+obi R²':>10} {'Δ obi':>9}")
        print("-" * 92)
        for b in present:
            rb = rets[b]
            n = len(rb)
            # forward return over fwd steps, past return over `past` steps
            fwd_ret = np.full(n, np.nan)
            fwd_ret[:n - fwd] = np.log(m[f"mid_{b}"].to_numpy()[fwd:] / m[f"mid_{b}"].to_numpy()[:n - fwd])
            own_past = np.full(n, np.nan)
            own_past[past:] = np.log(m[f"mid_{b}"].to_numpy()[past:] / m[f"mid_{b}"].to_numpy()[:n - past])
            for a in present:
                if a == b:
                    continue
                a_past = np.full(n, np.nan)
                a_past[past:] = np.log(m[f"mid_{a}"].to_numpy()[past:] / m[f"mid_{a}"].to_numpy()[:n - past])
                a_obi = m[f"obi_{a}"].to_numpy()
                b_obi = m[f"obi_{b}"].to_numpy()

                mask = ~(np.isnan(fwd_ret) | np.isnan(own_past) | np.isnan(a_past)
                         | np.isnan(a_obi) | np.isnan(b_obi))
                y = fwd_ret[mask]
                # Baseline is everything the target venue already knows about
                # itself: its own past return AND its own book imbalance.
                base = np.column_stack([own_past[mask], b_obi[mask]])
                r2_base = oos_r2(base, y)
                r2_ret = oos_r2(np.column_stack([base, a_past[mask]]), y)
                r2_obi = oos_r2(np.column_stack([base, a_obi[mask]]), y)
                print(f"{b:>13} {a:>13} {r2_base:>10.5f} {r2_ret:>10.5f} "
                      f"{r2_ret-r2_base:>9.5f} {r2_obi:>10.5f} {r2_obi-r2_base:>9.5f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
