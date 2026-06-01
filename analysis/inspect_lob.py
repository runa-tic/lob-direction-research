#!/usr/bin/env python3
"""
Chunked inspection of large LOB CSV files.
Reports row counts, snapshot_ok rate, mid stats, and label distributions.
"""

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect LOB CSV in chunks.")
    p.add_argument("--csv", required=True, help="Path to LOB CSV.")
    p.add_argument(
        "--time-step-ms",
        type=int,
        default=100,
        help="Sampling interval in ms (must match data).",
    )
    p.add_argument(
        "--horizons-ms",
        default="100,500,1000,2000,5000",
        help="Comma-separated horizons in ms.",
    )
    p.add_argument(
        "--deadbands-bp",
        default="0.5,1,2,5",
        help="Comma-separated deadbands in bp.",
    )
    p.add_argument("--chunk-size", type=int, default=200000)
    return p.parse_args()


def parse_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    args = parse_args()
    horizons = [int(x) for x in parse_list(args.horizons_ms)]
    deadbands = parse_list(args.deadbands_bp)

    # We only need mid and snapshot_ok.
    usecols = ["mid", "snapshot_ok"]
    total_rows = 0
    ok_rows = 0
    mid_min = None
    mid_max = None
    mid_sum = 0.0

    # Keep a rolling buffer of mids to compute deltas across chunks.
    max_h = max(horizons)
    h_steps = [h // args.time_step_ms for h in horizons]
    if any(h % args.time_step_ms != 0 for h in horizons):
        raise ValueError("All horizons must be multiples of time-step-ms.")

    # For distributions: dict[(horizon, deadband)] -> [down, flat, up]
    dist: Dict[tuple, np.ndarray] = {}
    for h in horizons:
        for d in deadbands:
            dist[(h, d)] = np.zeros(3, dtype=np.int64)

    carry = np.array([], dtype=np.float32)

    for chunk in pd.read_csv(args.csv, usecols=usecols, chunksize=args.chunk_size):
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        chunk = chunk.dropna(subset=["mid"])
        if "snapshot_ok" in chunk.columns:
            chunk = chunk[chunk["snapshot_ok"] == 1]

        mids = chunk["mid"].to_numpy(dtype=np.float32)
        if mids.size == 0:
            continue

        total_rows += len(chunk)
        ok_rows += len(chunk)
        cmin = float(np.min(mids))
        cmax = float(np.max(mids))
        mid_min = cmin if mid_min is None else min(mid_min, cmin)
        mid_max = cmax if mid_max is None else max(mid_max, cmax)
        mid_sum += float(np.sum(mids))

        # Prepend carry to allow horizon deltas across boundaries.
        if carry.size:
            mids_all = np.concatenate([carry, mids])
        else:
            mids_all = mids

        # Compute deltas for each horizon.
        for h_ms, h_step in zip(horizons, h_steps):
            if mids_all.size <= h_step:
                continue
            cur = mids_all[:-h_step]
            fut = mids_all[h_step:]
            delta_bp = (fut - cur) / cur * 1e4
            for d in deadbands:
                down = np.sum(delta_bp < -d)
                up = np.sum(delta_bp > d)
                flat = delta_bp.size - down - up
                dist[(h_ms, d)][0] += down
                dist[(h_ms, d)][1] += flat
                dist[(h_ms, d)][2] += up

        # Update carry with last max_h window
        keep = max(h_steps)
        carry = mids_all[-keep:] if keep > 0 else np.array([], dtype=np.float32)

    if total_rows == 0:
        print("No usable rows found.")
        return

    mid_mean = mid_sum / total_rows
    print(f"rows: {total_rows}")
    print(f"snapshot_ok: {ok_rows}/{total_rows} ({ok_rows/total_rows:.4f})")
    print(f"mid min/mean/max: {mid_min:.2f} / {mid_mean:.2f} / {mid_max:.2f}")

    for h in horizons:
        for d in deadbands:
            counts = dist[(h, d)]
            total = counts.sum()
            if total == 0:
                continue
            frac = counts / total
            print(
                f"horizon={h}ms deadband={d}bp "
                f"counts={counts.tolist()} frac={frac.tolist()}"
            )


if __name__ == "__main__":
    main()
