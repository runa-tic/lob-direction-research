#!/usr/bin/env python3
"""Run audit.py checks for selected symbols in a run directory."""

import argparse
from pathlib import Path

from audit import audit_csv, audit_log


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True)
    p.add_argument("--symbols", required=True, help="Comma-separated symbols")
    p.add_argument("--expected-step-ms", type=int, default=100)
    p.add_argument("--stale-threshold-ms", type=int, default=5000)
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.dir)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    for symbol in symbols:
        csvs = sorted(run_dir.glob(f"{symbol}_*.csv"))
        logs = sorted(run_dir.glob(f"{symbol}_*.log"))
        print(f"\n=== {symbol} ===")
        if csvs:
            csv_m = audit_csv(csvs[-1], args.expected_step_ms, args.stale_threshold_ms)
            print("CSV:", csvs[-1].name)
            print(
                f"rows={csv_m.rows} duration_s={csv_m.duration_s:.1f} "
                f"snapshot0_pct={csv_m.snapshot0_pct:.3f} "
                f"snapshot0_max_run_s={csv_m.snapshot0_max_run_s:.1f}"
            )
            print(
                f"gap_count={csv_m.gap_count} max_gap_ms={csv_m.max_gap_ms} "
                f"stale_pct={csv_m.stale_pct:.3f} stale_max_run_s={csv_m.stale_max_run_s:.1f}"
            )
            print(
                f"stale_lag_mean_ms={csv_m.stale_lag_mean_ms:.1f} "
                f"stale_lag_p95_ms={csv_m.stale_lag_p95_ms} "
                f"stale_lag_max_ms={csv_m.stale_lag_max_ms}"
            )
            print(
                f"event0_rows={csv_m.event0_rows} "
                f"nonpositive_spread_rows={csv_m.nonpositive_spread_rows}"
            )
        else:
            print("CSV: missing")

        if logs:
            log_m = audit_log(logs[-1], args.stale_threshold_ms)
            print("LOG:", logs[-1].name)
            print(
                f"lines={log_m.lines} connected_seen={log_m.connected_seen} "
                f"done_seen={log_m.done_seen} warn_count={log_m.warn_count} "
                f"error_count={log_m.error_count}"
            )
            print(
                f"reconnect_count={log_m.reconnect_count} "
                f"stale_stop_count={log_m.stale_stop_count} "
                f"ws_unsynced_warn_count={log_m.ws_unsynced_warn_count}"
            )
            print(
                f"no_ws_warn_count={log_m.no_ws_warn_count} "
                f"no_updates_warn_count={log_m.no_updates_warn_count} "
                f"ws_msgs_resets={log_m.ws_msgs_resets} "
                f"ws_msgs_nonincreasing={log_m.ws_msgs_nonincreasing}"
            )
            print(
                f"staleness_samples={log_m.staleness_samples} "
                f"staleness_over_threshold_count={log_m.staleness_over_threshold_count} "
                f"staleness_mean_ms={log_m.staleness_mean_ms:.1f} "
                f"staleness_p95_ms={log_m.staleness_p95_ms:.1f} "
                f"staleness_abs_max_ms={log_m.staleness_abs_max_ms:.1f}"
            )
        else:
            print("LOG: missing")


if __name__ == "__main__":
    main()
