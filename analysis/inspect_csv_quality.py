#!/usr/bin/env python3
"""Print basic LOB CSV quality/staleness statistics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run_lengths(changed):
    runs = []
    cur = 1
    for is_changed in changed[1:]:
        if is_changed:
            runs.append(cur)
            cur = 1
        else:
            cur += 1
    runs.append(cur)
    return np.asarray(runs, dtype=np.int64)


def summarize(path):
    cols = ["elapsed_ms", "snapshot_ok", "last_update_id", "mid", "spread"]
    df = pd.read_csv(path, usecols=cols)
    n = len(df)
    changed = df["last_update_id"].diff().fillna(1).ne(0).to_numpy()
    runs = run_lengths(changed)
    run_seconds = runs * 0.1
    spread_bp = df["spread"] / df["mid"] * 1e4

    stale_fracs = {}
    for threshold in (3, 10, 60):
        stale_rows = int(runs[run_seconds >= threshold].sum())
        stale_fracs[threshold] = stale_rows / max(1, n)

    print(f"\n{Path(path).name}")
    print(f"rows={n} duration_h={n * 0.1 / 3600:.2f}")
    print(f"snapshot_ok_frac={df['snapshot_ok'].mean():.6f}")
    print(
        f"update_changes={int(changed.sum())} "
        f"changes_per_min={changed.sum() / (n * 0.1 / 60):.2f}"
    )
    print(
        "unchanged_run_seconds "
        f"p50={np.quantile(run_seconds, 0.50):.2f} "
        f"p90={np.quantile(run_seconds, 0.90):.2f} "
        f"p99={np.quantile(run_seconds, 0.99):.2f} "
        f"max={run_seconds.max():.2f}"
    )
    print(
        "row_frac_in_unchanged_runs "
        + " ".join(f">={k}s={v:.4f}" for k, v in stale_fracs.items())
    )
    print(f"mid_change_frac={df['mid'].diff().fillna(0).ne(0).mean():.6f}")
    print(
        "spread_bp "
        f"mean={spread_bp.mean():.4f} "
        f"p50={spread_bp.quantile(0.50):.4f} "
        f"p90={spread_bp.quantile(0.90):.4f} "
        f"p99={spread_bp.quantile(0.99):.4f}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csvs", nargs="+")
    args = p.parse_args()
    for path in args.csvs:
        summarize(path)


if __name__ == "__main__":
    main()
