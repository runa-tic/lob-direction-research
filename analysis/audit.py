#!/usr/bin/env python3
"""
Audit Binance LOB run directories for per-symbol CSV/log data quality.

Checks:
- CSV continuity (timestamp monotonicity, sampling gaps, snapshot flags)
- CSV staleness (snapshot_ts - event_ts)
- Log websocket health (warnings/errors/reconnects/stale stops)

Usage:
  python audit.py --dir /path/to/run_dir
  python audit.py --dir /path/to/run_dir --json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple


LOG_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)_.+\.log$")
CSV_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)_.+\.csv$")
STALE_RE = re.compile(r"staleness_ms=([\-0-9\.nan]+)")
WS_MSG_RE = re.compile(r"ws_msgs=(\d+)")


@dataclass
class CsvMetrics:
    file: str
    rows: int
    start_utc: Optional[str]
    end_utc: Optional[str]
    duration_s: float
    elapsed_backwards: int
    snapshot_backwards: int
    event_backwards: int
    gap_count: int
    max_gap_ms: int
    snapshot0_rows: int
    snapshot0_pct: float
    snapshot0_max_run_rows: int
    snapshot0_max_run_s: float
    stale_rows: int
    stale_pct: float
    stale_max_run_rows: int
    stale_max_run_s: float
    stale_lag_mean_ms: float
    stale_lag_p95_ms: int
    stale_lag_max_ms: int
    event0_rows: int
    nonpositive_spread_rows: int


@dataclass
class LogMetrics:
    file: str
    lines: int
    connected_seen: bool
    done_seen: bool
    warn_count: int
    error_count: int
    reconnect_count: int
    stale_stop_count: int
    ws_unsynced_warn_count: int
    no_ws_warn_count: int
    no_updates_warn_count: int
    ws_msgs_resets: int
    ws_msgs_nonincreasing: int
    staleness_samples: int
    staleness_over_threshold_count: int
    staleness_mean_ms: float
    staleness_p95_ms: float
    staleness_abs_max_ms: float


@dataclass
class PairReport:
    symbol: str
    csv: Optional[CsvMetrics]
    log: Optional[LogMetrics]
    websocket_failure: Optional[bool]


@dataclass
class Interval:
    start_utc: str
    end_utc: str
    duration_s: float
    samples: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit CSV+log continuity/staleness/ws health.")
    p.add_argument("--dir", required=True, help="Run directory containing *.csv and *.log")
    p.add_argument(
        "--expected-step-ms",
        type=int,
        default=100,
        help="Expected snapshot interval in ms (default: 100)",
    )
    p.add_argument(
        "--stale-threshold-ms",
        type=int,
        default=5000,
        help="Staleness threshold in ms for stale row counting (default: 5000)",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument(
        "--intersection-window-s",
        type=int,
        default=60,
        help="Window size in seconds for relaxed intersection calculation (default: 60)",
    )
    p.add_argument(
        "--intersection-max-stale-pct",
        type=float,
        default=5.0,
        help="Max staleness percent per symbol/window for relaxed intersection (default: 5.0)",
    )
    return p.parse_args()


def ms_to_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def quantile_p95(values: List[float]) -> float:
    if not values:
        return -1.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    idx = int(math.ceil(0.95 * len(ordered))) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return float(ordered[idx])


def ms_to_bucket(ts_ms: int, window_s: int) -> int:
    return (ts_ms // (window_s * 1000)) * (window_s * 1000)


def discover_pairs(run_dir: Path) -> Dict[str, Dict[str, Path]]:
    pairs: Dict[str, Dict[str, Path]] = {}
    for entry in sorted(run_dir.iterdir()):
        if not entry.is_file():
            continue
        m_log = LOG_RE.match(entry.name)
        if m_log:
            sym = m_log.group("symbol")
            pairs.setdefault(sym, {})["log"] = entry
            continue
        m_csv = CSV_RE.match(entry.name)
        if m_csv:
            sym = m_csv.group("symbol")
            pairs.setdefault(sym, {})["csv"] = entry
    return pairs


def parse_int_like(raw: str) -> int:
    return int(float(raw))


def parse_float_like(raw: str) -> float:
    return float(raw)


def row_is_good(snapshot_ok: int, snapshot_ts: int, event_ts: int, stale_threshold_ms: int) -> bool:
    if snapshot_ok != 1:
        return False
    if event_ts == 0:
        return False
    return (snapshot_ts - event_ts) <= stale_threshold_ms


def audit_csv(path: Path, expected_step_ms: int, stale_threshold_ms: int) -> CsvMetrics:
    rows = 0
    first_snapshot = None
    last_snapshot = None
    prev_elapsed = None
    prev_snapshot = None
    prev_event = None

    elapsed_backwards = 0
    snapshot_backwards = 0
    event_backwards = 0
    gap_count = 0
    max_gap_ms = 0

    snapshot0_rows = 0
    snapshot0_run = 0
    snapshot0_max_run = 0

    stale_rows = 0
    stale_run = 0
    stale_max_run = 0
    lag_vals: List[int] = []
    event0_rows = 0
    nonpositive_spread_rows = 0

    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows += 1
            try:
                elapsed = parse_int_like(row["elapsed_ms"])
                snapshot = parse_int_like(row["snapshot_ts"])
                event = parse_int_like(row["event_ts"])
                snapshot_ok = parse_int_like(row["snapshot_ok"])
            except Exception:
                continue

            spread_raw = row.get("spread", "")
            spread = math.nan
            if spread_raw not in ("", "nan", "NaN"):
                try:
                    spread = parse_float_like(spread_raw)
                except Exception:
                    spread = math.nan

            if first_snapshot is None:
                first_snapshot = snapshot
            last_snapshot = snapshot

            if prev_elapsed is not None and elapsed < prev_elapsed:
                elapsed_backwards += 1

            if prev_snapshot is not None:
                delta = snapshot - prev_snapshot
                if delta < 0:
                    snapshot_backwards += 1
                if delta > expected_step_ms:
                    gap_count += 1
                    if delta > max_gap_ms:
                        max_gap_ms = delta

            if prev_event is not None and event != 0 and prev_event != 0 and event < prev_event:
                event_backwards += 1

            if snapshot_ok == 0:
                snapshot0_rows += 1
                snapshot0_run += 1
                if snapshot0_run > snapshot0_max_run:
                    snapshot0_max_run = snapshot0_run
            else:
                snapshot0_run = 0

            is_stale = False
            if event == 0:
                event0_rows += 1
            else:
                lag = snapshot - event
                lag_vals.append(lag)
                if lag > stale_threshold_ms:
                    stale_rows += 1
                    is_stale = True

            if is_stale:
                stale_run += 1
                if stale_run > stale_max_run:
                    stale_max_run = stale_run
            else:
                stale_run = 0

            if not math.isnan(spread) and spread <= 0:
                nonpositive_spread_rows += 1

            prev_elapsed = elapsed
            prev_snapshot = snapshot
            prev_event = event

    duration_s = 0.0
    start_utc = None
    end_utc = None
    if first_snapshot is not None and last_snapshot is not None:
        duration_s = (last_snapshot - first_snapshot) / 1000.0
        start_utc = ms_to_utc(first_snapshot)
        end_utc = ms_to_utc(last_snapshot)

    stale_lag_mean = round(sum(lag_vals) / len(lag_vals), 2) if lag_vals else -1.0
    stale_lag_p95 = int(round(quantile_p95([float(x) for x in lag_vals]))) if lag_vals else -1
    stale_lag_max = max(lag_vals) if lag_vals else -1

    return CsvMetrics(
        file=path.name,
        rows=rows,
        start_utc=start_utc,
        end_utc=end_utc,
        duration_s=round(duration_s, 2),
        elapsed_backwards=elapsed_backwards,
        snapshot_backwards=snapshot_backwards,
        event_backwards=event_backwards,
        gap_count=gap_count,
        max_gap_ms=max_gap_ms,
        snapshot0_rows=snapshot0_rows,
        snapshot0_pct=round((snapshot0_rows / rows * 100.0), 2) if rows else 0.0,
        snapshot0_max_run_rows=snapshot0_max_run,
        snapshot0_max_run_s=round(snapshot0_max_run / 10.0, 1),
        stale_rows=stale_rows,
        stale_pct=round((stale_rows / rows * 100.0), 2) if rows else 0.0,
        stale_max_run_rows=stale_max_run,
        stale_max_run_s=round(stale_max_run / 10.0, 1),
        stale_lag_mean_ms=stale_lag_mean,
        stale_lag_p95_ms=stale_lag_p95,
        stale_lag_max_ms=stale_lag_max,
        event0_rows=event0_rows,
        nonpositive_spread_rows=nonpositive_spread_rows,
    )


def csv_row_iter(path: Path) -> Iterator[Tuple[int, int, int, int]]:
    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                elapsed = parse_int_like(row["elapsed_ms"])
                snapshot = parse_int_like(row["snapshot_ts"])
                event = parse_int_like(row["event_ts"])
                snapshot_ok = parse_int_like(row["snapshot_ok"])
            except Exception:
                continue
            yield elapsed, snapshot, snapshot_ok, event


def compute_strict_intersection(
    csv_paths: Dict[str, Path], stale_threshold_ms: int
) -> Tuple[List[Interval], int]:
    symbols = sorted(csv_paths.keys())
    if not symbols:
        return [], 0

    iters = {sym: csv_row_iter(csv_paths[sym]) for sym in symbols}
    cur: Dict[str, Optional[Tuple[int, int, int, int]]] = {}
    for sym in symbols:
        cur[sym] = next(iters[sym], None)
        if cur[sym] is None:
            return [], 0

    intervals: List[Interval] = []
    aligned_samples = 0
    run_start = None
    run_end = None
    run_samples = 0

    while all(cur[sym] is not None for sym in symbols):
        elapsed_vals = [cur[sym][0] for sym in symbols]  # type: ignore[index]
        min_elapsed = min(elapsed_vals)
        max_elapsed = max(elapsed_vals)
        if min_elapsed == max_elapsed:
            aligned_samples += 1
            all_good = True
            ts = None
            for sym in symbols:
                _elapsed, snapshot_ts, snapshot_ok, event = cur[sym]  # type: ignore[misc]
                if ts is None:
                    ts = snapshot_ts
                if not row_is_good(snapshot_ok, snapshot_ts, event, stale_threshold_ms):
                    all_good = False
                    break
            if all_good:
                if run_start is None:
                    run_start = ts
                    run_end = ts
                    run_samples = 1
                else:
                    run_end = ts
                    run_samples += 1
            else:
                if run_start is not None and run_end is not None:
                    intervals.append(
                        Interval(
                            start_utc=ms_to_utc(run_start),
                            end_utc=ms_to_utc(run_end),
                            duration_s=round((run_end - run_start) / 1000.0, 2),
                            samples=run_samples,
                        )
                    )
                    run_start = None
                    run_end = None
                    run_samples = 0
            for sym in symbols:
                cur[sym] = next(iters[sym], None)
        else:
            for sym in symbols:
                while cur[sym] is not None and cur[sym][0] < max_elapsed:  # type: ignore[index]
                    cur[sym] = next(iters[sym], None)

    if run_start is not None and run_end is not None:
        intervals.append(
            Interval(
                start_utc=ms_to_utc(run_start),
                end_utc=ms_to_utc(run_end),
                duration_s=round((run_end - run_start) / 1000.0, 2),
                samples=run_samples,
            )
        )

    return intervals, aligned_samples


def compute_relaxed_intersection(
    csv_paths: Dict[str, Path], stale_threshold_ms: int, window_s: int, max_stale_pct: float
) -> List[Interval]:
    symbols = sorted(csv_paths.keys())
    if not symbols:
        return []

    per_symbol: Dict[str, Dict[int, List[int]]] = {}
    for sym in symbols:
        per_symbol[sym] = {}
        for _elapsed, snapshot, snapshot_ok, event in csv_row_iter(csv_paths[sym]):
            bucket = ms_to_bucket(snapshot, window_s)
            acc = per_symbol[sym].setdefault(bucket, [0, 0])  # [rows, stale]
            acc[0] += 1
            if event != 0 and (snapshot - event) > stale_threshold_ms:
                acc[1] += 1

    common_buckets = set(per_symbol[symbols[0]].keys())
    for sym in symbols[1:]:
        common_buckets &= set(per_symbol[sym].keys())

    good_buckets: List[int] = []
    for bucket in sorted(common_buckets):
        ok = True
        for sym in symbols:
            rows, stale = per_symbol[sym][bucket]
            if rows == 0:
                ok = False
                break
            stale_pct = (stale / rows) * 100.0
            if stale_pct > max_stale_pct:
                ok = False
                break
        if ok:
            good_buckets.append(bucket)

    intervals: List[Interval] = []
    if not good_buckets:
        return intervals

    run_start = good_buckets[0]
    run_prev = good_buckets[0]
    run_count = 1
    step = window_s * 1000

    for bucket in good_buckets[1:]:
        if bucket == run_prev + step:
            run_prev = bucket
            run_count += 1
            continue
        end_ms = run_prev + step
        intervals.append(
            Interval(
                start_utc=ms_to_utc(run_start),
                end_utc=ms_to_utc(end_ms),
                duration_s=round((end_ms - run_start) / 1000.0, 2),
                samples=run_count,
            )
        )
        run_start = bucket
        run_prev = bucket
        run_count = 1

    end_ms = run_prev + step
    intervals.append(
        Interval(
            start_utc=ms_to_utc(run_start),
            end_utc=ms_to_utc(end_ms),
            duration_s=round((end_ms - run_start) / 1000.0, 2),
            samples=run_count,
        )
    )
    return intervals


def audit_log(path: Path, stale_threshold_ms: int) -> LogMetrics:
    lines = 0
    connected_seen = False
    done_seen = False
    warn_count = 0
    error_count = 0
    reconnect_count = 0
    stale_stop_count = 0
    ws_unsynced_warn_count = 0
    no_ws_warn_count = 0
    no_updates_warn_count = 0
    ws_msgs_resets = 0
    ws_msgs_nonincreasing = 0
    prev_ws_msgs = None

    staleness_vals: List[float] = []
    staleness_over_threshold_count = 0

    with path.open("r", errors="ignore") as fh:
        for line in fh:
            lines += 1
            lo = line.lower()
            if "[info] websocket connected" in lo:
                connected_seen = True
            if "[done]" in lo:
                done_seen = True
            if line.startswith("[warn]"):
                warn_count += 1
            if line.startswith("[error]"):
                error_count += 1
            if "reconnect" in lo:
                reconnect_count += 1
            if "stale for >60s; stopping" in lo:
                stale_stop_count += 1
            if "[warn] ws unsynced" in lo:
                ws_unsynced_warn_count += 1
            if "[warn] no ws messages received" in lo:
                no_ws_warn_count += 1
            if "[warn] no updates applied" in lo:
                no_updates_warn_count += 1

            ms = STALE_RE.search(line)
            if ms:
                raw = ms.group(1)
                if raw != "nan":
                    try:
                        value = float(raw)
                        staleness_vals.append(value)
                        if value > stale_threshold_ms:
                            staleness_over_threshold_count += 1
                    except Exception:
                        pass

            wm = WS_MSG_RE.search(line)
            if wm:
                cur = int(wm.group(1))
                if prev_ws_msgs is not None:
                    if cur < prev_ws_msgs:
                        ws_msgs_resets += 1
                    if cur <= prev_ws_msgs:
                        ws_msgs_nonincreasing += 1
                prev_ws_msgs = cur

    staleness_mean = round(sum(staleness_vals) / len(staleness_vals), 2) if staleness_vals else -1.0
    staleness_p95 = round(quantile_p95(staleness_vals), 2) if staleness_vals else -1.0
    staleness_abs_max = (
        round(max(abs(x) for x in staleness_vals), 2) if staleness_vals else -1.0
    )

    return LogMetrics(
        file=path.name,
        lines=lines,
        connected_seen=connected_seen,
        done_seen=done_seen,
        warn_count=warn_count,
        error_count=error_count,
        reconnect_count=reconnect_count,
        stale_stop_count=stale_stop_count,
        ws_unsynced_warn_count=ws_unsynced_warn_count,
        no_ws_warn_count=no_ws_warn_count,
        no_updates_warn_count=no_updates_warn_count,
        ws_msgs_resets=ws_msgs_resets,
        ws_msgs_nonincreasing=ws_msgs_nonincreasing,
        staleness_samples=len(staleness_vals),
        staleness_over_threshold_count=staleness_over_threshold_count,
        staleness_mean_ms=staleness_mean,
        staleness_p95_ms=staleness_p95,
        staleness_abs_max_ms=staleness_abs_max,
    )


def pair_failure(csv_m: Optional[CsvMetrics], log_m: Optional[LogMetrics]) -> Optional[bool]:
    if csv_m is None and log_m is None:
        return None
    if csv_m is None or log_m is None:
        return True
    return bool(
        log_m.stale_stop_count > 0
        or log_m.error_count > 0
        or csv_m.snapshot_backwards > 0
        or csv_m.gap_count > 0
    )


def print_text_report(
    reports: Iterable[PairReport],
    run_dir: Path,
    stale_threshold_ms: int,
    strict_intervals: List[Interval],
    strict_aligned_samples: int,
    relaxed_intervals: List[Interval],
    intersection_window_s: int,
    intersection_max_stale_pct: float,
) -> None:
    print(f"Directory: {run_dir}")
    print(f"Stale threshold: {stale_threshold_ms}ms")
    print("")
    print(
        "symbol | files | rows | duration_h | stale_pct | max_stale_run_s | "
        "snapshot0_pct | gaps | ws_reconnect | stale_stop | errors | websocket_failure"
    )
    print("-" * 140)
    for rep in reports:
        csv_m = rep.csv
        log_m = rep.log
        files = (
            ("csv" if csv_m else "")
            + ("+log" if csv_m and log_m else "log" if log_m and not csv_m else "")
        ) or "none"
        rows = csv_m.rows if csv_m else "-"
        dur_h = f"{(csv_m.duration_s / 3600):.2f}" if csv_m else "-"
        stale_pct = f"{csv_m.stale_pct:.2f}" if csv_m else "-"
        max_stale = f"{csv_m.stale_max_run_s:.1f}" if csv_m else "-"
        snap0_pct = f"{csv_m.snapshot0_pct:.2f}" if csv_m else "-"
        gaps = csv_m.gap_count if csv_m else "-"
        reconn = log_m.reconnect_count if log_m else "-"
        stale_stop = log_m.stale_stop_count if log_m else "-"
        errors = log_m.error_count if log_m else "-"
        ws_fail = rep.websocket_failure if rep.websocket_failure is not None else "-"
        print(
            f"{rep.symbol} | {files} | {rows} | {dur_h} | {stale_pct} | {max_stale} | "
            f"{snap0_pct} | {gaps} | {reconn} | {stale_stop} | {errors} | {ws_fail}"
        )
    print("")
    strict_total_s = round(sum(x.duration_s for x in strict_intervals), 2)
    strict_total_h = round(strict_total_s / 3600.0, 4)
    print(
        f"Strict intersection (all symbols good per 100ms tick): "
        f"{len(strict_intervals)} period(s), total={strict_total_s}s ({strict_total_h}h), "
        f"aligned_samples={strict_aligned_samples}"
    )
    for idx, intr in enumerate(strict_intervals[:20], start=1):
        print(
            f"  {idx}. {intr.start_utc} -> {intr.end_utc} "
            f"(duration_s={intr.duration_s}, samples={intr.samples})"
        )
    if len(strict_intervals) > 20:
        print(f"  ... {len(strict_intervals) - 20} more period(s)")

    relaxed_total_s = round(sum(x.duration_s for x in relaxed_intervals), 2)
    relaxed_total_h = round(relaxed_total_s / 3600.0, 4)
    print(
        f"Relaxed intersection (all symbols <= {intersection_max_stale_pct}% stale per "
        f"{intersection_window_s}s window): {len(relaxed_intervals)} period(s), "
        f"total={relaxed_total_s}s ({relaxed_total_h}h)"
    )
    for idx, intr in enumerate(relaxed_intervals[:20], start=1):
        print(
            f"  {idx}. {intr.start_utc} -> {intr.end_utc} "
            f"(duration_s={intr.duration_s}, windows={intr.samples})"
        )
    if len(relaxed_intervals) > 20:
        print(f"  ... {len(relaxed_intervals) - 20} more period(s)")

    print("")
    print("Per-symbol details:")
    for rep in reports:
        print(f"\n[{rep.symbol}]")
        if rep.csv:
            c = rep.csv
            print(
                f"  CSV {c.file}: rows={c.rows}, start_utc={c.start_utc}, end_utc={c.end_utc}, "
                f"duration_s={c.duration_s}, gap_count={c.gap_count}, max_gap_ms={c.max_gap_ms}"
            )
            print(
                f"  stale_rows={c.stale_rows} ({c.stale_pct}%), max_stale_run_s={c.stale_max_run_s}, "
                f"lag_mean/p95/max_ms={c.stale_lag_mean_ms}/{c.stale_lag_p95_ms}/{c.stale_lag_max_ms}"
            )
            print(
                f"  snapshot0_rows={c.snapshot0_rows} ({c.snapshot0_pct}%), "
                f"snapshot0_max_run_s={c.snapshot0_max_run_s}, event0_rows={c.event0_rows}"
            )
            print(
                f"  backwards elapsed/snapshot/event={c.elapsed_backwards}/{c.snapshot_backwards}/{c.event_backwards}, "
                f"nonpositive_spread_rows={c.nonpositive_spread_rows}"
            )
        else:
            print("  CSV missing")
        if rep.log:
            l = rep.log
            print(
                f"  LOG {l.file}: lines={l.lines}, connected={l.connected_seen}, done={l.done_seen}, "
                f"warn={l.warn_count}, error={l.error_count}"
            )
            print(
                f"  reconnect={l.reconnect_count}, stale_stop={l.stale_stop_count}, "
                f"ws_unsynced_warn={l.ws_unsynced_warn_count}, no_ws_warn={l.no_ws_warn_count}, "
                f"no_updates_warn={l.no_updates_warn_count}"
            )
            print(
                f"  ws_msgs_resets/nonincreasing={l.ws_msgs_resets}/{l.ws_msgs_nonincreasing}, "
                f"staleness samples={l.staleness_samples}, over_threshold={l.staleness_over_threshold_count}, "
                f"staleness mean/p95/absmax_ms={l.staleness_mean_ms}/{l.staleness_p95_ms}/{l.staleness_abs_max_ms}"
            )
        else:
            print("  LOG missing")
        print(f"  websocket_failure={rep.websocket_failure}")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Directory not found: {run_dir}")

    pairs = discover_pairs(run_dir)
    reports: List[PairReport] = []
    csv_paths_for_intersection: Dict[str, Path] = {}
    for symbol in sorted(pairs.keys()):
        csv_m = None
        log_m = None
        csv_path = pairs[symbol].get("csv")
        log_path = pairs[symbol].get("log")
        if csv_path:
            csv_paths_for_intersection[symbol] = csv_path
            csv_m = audit_csv(
                csv_path, expected_step_ms=args.expected_step_ms, stale_threshold_ms=args.stale_threshold_ms
            )
        if log_path:
            log_m = audit_log(log_path, stale_threshold_ms=args.stale_threshold_ms)
        reports.append(
            PairReport(
                symbol=symbol,
                csv=csv_m,
                log=log_m,
                websocket_failure=pair_failure(csv_m, log_m),
            )
        )

    strict_intervals, strict_aligned_samples = compute_strict_intersection(
        csv_paths_for_intersection, args.stale_threshold_ms
    )
    relaxed_intervals = compute_relaxed_intersection(
        csv_paths_for_intersection,
        stale_threshold_ms=args.stale_threshold_ms,
        window_s=args.intersection_window_s,
        max_stale_pct=args.intersection_max_stale_pct,
    )

    if args.json:
        payload = {
            "directory": str(run_dir),
            "expected_step_ms": args.expected_step_ms,
            "stale_threshold_ms": args.stale_threshold_ms,
            "intersection_window_s": args.intersection_window_s,
            "intersection_max_stale_pct": args.intersection_max_stale_pct,
            "strict_intersection": {
                "aligned_samples": strict_aligned_samples,
                "periods": [asdict(x) for x in strict_intervals],
            },
            "relaxed_intersection": {
                "periods": [asdict(x) for x in relaxed_intervals],
            },
            "reports": [asdict(x) for x in reports],
        }
        print(json.dumps(payload, indent=2))
        return

    print_text_report(
        reports=reports,
        run_dir=run_dir,
        stale_threshold_ms=args.stale_threshold_ms,
        strict_intervals=strict_intervals,
        strict_aligned_samples=strict_aligned_samples,
        relaxed_intervals=relaxed_intervals,
        intersection_window_s=args.intersection_window_s,
        intersection_max_stale_pct=args.intersection_max_stale_pct,
    )


if __name__ == "__main__":
    main()
