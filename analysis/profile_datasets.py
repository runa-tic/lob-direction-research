#!/usr/bin/env python3
"""
Profile collected Binance LOB CSV datasets.

Outputs:
- data_profile/overall_summary.csv
- data_profile/all_symbols_hourly.csv
- data_profile/<SYMBOL>_hourly.csv
- simple SVG charts for hourly mid-price, +/-2% liquidity, top-50 liquidity,
  spread, staleness, and imbalance.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional


CSV_RE = re.compile(r"^([A-Z0-9]+)_.+\.csv$")


@dataclass
class Bucket:
    symbol: str
    hour_ms: int
    rows: int = 0
    valid_rows: int = 0
    stale_rows: int = 0
    mid_sum: float = 0.0
    mid_first: Optional[float] = None
    mid_last: Optional[float] = None
    mid_min: float = math.inf
    mid_max: float = -math.inf
    spread_bps_sum: float = 0.0
    depth50_notional_sum: float = 0.0
    band2pct_notional_sum: float = 0.0
    top1_notional_sum: float = 0.0
    imbalance_top5_sum: float = 0.0


def finite_float(value: str) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def symbol_from_name(path: Path) -> str:
    m = CSV_RE.match(path.name)
    return m.group(1) if m else path.stem


def utc_hour(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def emit_bucket(b: Bucket) -> dict[str, object]:
    mid_first = b.mid_first if b.mid_first is not None else math.nan
    mid_last = b.mid_last if b.mid_last is not None else math.nan
    return {
        "symbol": b.symbol,
        "hour_utc": utc_hour(b.hour_ms),
        "rows": b.rows,
        "valid_rows": b.valid_rows,
        "stale_rows": b.stale_rows,
        "stale_pct": round(100 * b.stale_rows / b.rows, 4) if b.rows else 0,
        "mid_open": mid_first,
        "mid_close": mid_last,
        "mid_avg": round(b.mid_sum / b.rows, 10) if b.rows else math.nan,
        "mid_min": b.mid_min,
        "mid_max": b.mid_max,
        "mid_return_pct": round(100 * (mid_last / mid_first - 1), 6)
        if b.rows and mid_first
        else "",
        "avg_spread_bps": round(b.spread_bps_sum / b.rows, 6) if b.rows else math.nan,
        "avg_top1_notional": round(b.top1_notional_sum / b.rows, 4) if b.rows else math.nan,
        "avg_depth50_notional": round(b.depth50_notional_sum / b.rows, 4)
        if b.rows
        else math.nan,
        "avg_band2pct_notional": round(b.band2pct_notional_sum / b.rows, 4)
        if b.rows
        else math.nan,
        "avg_top5_imbalance": round(b.imbalance_top5_sum / b.rows, 8)
        if b.rows
        else math.nan,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_svg(path: Path, rows: list[dict[str, object]], field: str, title: str, stroke: str) -> None:
    values = []
    for row in rows:
        x = finite_float(str(row.get(field, "")))
        if x is not None:
            values.append(x)
    if len(values) < 2:
        return
    width, height = 900, 280
    pad_l, pad_r, pad_t, pad_b = 80, 24, 36, 44
    v_min, v_max = min(values), max(values)
    if v_min == v_max:
        v_max = v_min + 1
    points = []
    for i, row in enumerate(rows):
        value = finite_float(str(row.get(field, "")))
        if value is None:
            continue
        x = pad_l + (width - pad_l - pad_r) * (i / max(1, len(rows) - 1))
        y = pad_t + (height - pad_t - pad_b) * (1 - (value - v_min) / (v_max - v_min))
        points.append(f"{x:.2f},{y:.2f}")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{pad_l}" y="24" font-family="Arial" font-size="16" fill="#111827">{title}</text>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height-pad_b}" stroke="#9ca3af"/>
  <line x1="{pad_l}" y1="{height-pad_b}" x2="{width-pad_r}" y2="{height-pad_b}" stroke="#9ca3af"/>
  <text x="8" y="{pad_t+5}" font-family="Arial" font-size="11" fill="#4b5563">{v_max:.4g}</text>
  <text x="8" y="{height-pad_b}" font-family="Arial" font-size="11" fill="#4b5563">{v_min:.4g}</text>
  <polyline fill="none" stroke="{stroke}" stroke-width="2" points="{' '.join(points)}"/>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def profile_csv(path: Path, out_dir: Path, levels: int, band_pct: float, stale_threshold_ms: int) -> tuple[dict[str, object], list[dict[str, object]]]:
    symbol = symbol_from_name(path)
    hourly: list[dict[str, object]] = []
    bucket: Optional[Bucket] = None
    total = Bucket(symbol=symbol, hour_ms=0)

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            snapshot_ts = finite_float(row.get("snapshot_ts", ""))
            event_ts = finite_float(row.get("event_ts", ""))
            mid = finite_float(row.get("mid", ""))
            spread = finite_float(row.get("spread", ""))
            ok = finite_float(row.get("snapshot_ok", ""))
            if snapshot_ts is None or event_ts is None or mid is None or spread is None or ok is None:
                continue

            hour_ms = int(snapshot_ts // 3_600_000 * 3_600_000)
            if bucket is None or bucket.hour_ms != hour_ms:
                if bucket is not None and bucket.rows:
                    hourly.append(emit_bucket(bucket))
                bucket = Bucket(symbol=symbol, hour_ms=hour_ms)

            depth50 = 0.0
            band = 0.0
            top1 = 0.0
            bid_top5 = 0.0
            ask_top5 = 0.0
            lo = mid * (1 - band_pct)
            hi = mid * (1 + band_pct)

            for lvl in range(1, levels + 1):
                bp = finite_float(row.get(f"bid_px_{lvl}", ""))
                bs = finite_float(row.get(f"bid_sz_{lvl}", ""))
                ap = finite_float(row.get(f"ask_px_{lvl}", ""))
                az = finite_float(row.get(f"ask_sz_{lvl}", ""))
                if bp is None or bs is None or ap is None or az is None:
                    continue
                bid_notional = bp * bs
                ask_notional = ap * az
                depth50 += bid_notional + ask_notional
                if bp >= lo:
                    band += bid_notional
                if ap <= hi:
                    band += ask_notional
                if lvl == 1:
                    top1 = bid_notional + ask_notional
                if lvl <= 5:
                    bid_top5 += bs
                    ask_top5 += az

            imbalance = (bid_top5 - ask_top5) / (bid_top5 + ask_top5) if (bid_top5 + ask_top5) else 0.0
            is_stale = (snapshot_ts - event_ts) > stale_threshold_ms
            spread_bps = 10000 * spread / mid if mid else 0.0

            for b in (bucket, total):
                assert b is not None
                b.rows += 1
                b.valid_rows += int(ok == 1)
                b.stale_rows += int(is_stale)
                b.mid_sum += mid
                if b.mid_first is None:
                    b.mid_first = mid
                b.mid_last = mid
                b.mid_min = min(b.mid_min, mid)
                b.mid_max = max(b.mid_max, mid)
                b.spread_bps_sum += spread_bps
                b.depth50_notional_sum += depth50
                b.band2pct_notional_sum += band
                b.top1_notional_sum += top1
                b.imbalance_top5_sum += imbalance

    if bucket is not None and bucket.rows:
        hourly.append(emit_bucket(bucket))

    write_csv(out_dir / f"{symbol}_hourly.csv", hourly)
    write_svg(out_dir / f"{symbol}_mid_avg.svg", hourly, "mid_avg", f"{symbol} hourly average mid-price", "#2563eb")
    write_svg(out_dir / f"{symbol}_band2pct_liquidity.svg", hourly, "avg_band2pct_notional", f"{symbol} avg liquidity within +/-2% of mid", "#059669")
    write_svg(out_dir / f"{symbol}_depth50_liquidity.svg", hourly, "avg_depth50_notional", f"{symbol} avg total top-50 notional liquidity", "#dc2626")
    write_svg(out_dir / f"{symbol}_spread_bps.svg", hourly, "avg_spread_bps", f"{symbol} hourly average spread, bps", "#7c3aed")
    write_svg(out_dir / f"{symbol}_stale_pct.svg", hourly, "stale_pct", f"{symbol} hourly stale rows, percent", "#ea580c")
    write_svg(out_dir / f"{symbol}_top5_imbalance.svg", hourly, "avg_top5_imbalance", f"{symbol} hourly average top-5 imbalance", "#0891b2")

    summary = emit_bucket(total)
    summary.pop("hour_utc", None)
    summary["hours"] = len(hourly)
    return summary, hourly


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data")
    parser.add_argument("--out", default="data_profile")
    parser.add_argument("--levels", type=int, default=50)
    parser.add_argument("--band-pct", type=float, default=0.02)
    parser.add_argument("--stale-threshold-ms", type=int, default=5000)
    parser.add_argument(
        "--exclude",
        default="",
        help="Comma-separated symbols to exclude; default keeps all collected pairs.",
    )
    args = parser.parse_args()

    data_dir = Path(args.dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude = {x.strip().upper() for x in args.exclude.split(",") if x.strip()}

    summaries: list[dict[str, object]] = []
    all_hourly: list[dict[str, object]] = []
    csv_files = sorted(data_dir.glob("*.csv"))
    for file in csv_files:
        symbol = symbol_from_name(file)
        if symbol in exclude:
            print(f"Skipping {symbol}")
            continue
        print(f"Profiling {symbol}...")
        summary, hourly = profile_csv(file, out_dir, args.levels, args.band_pct, args.stale_threshold_ms)
        summaries.append(summary)
        all_hourly.extend(hourly)
        print(f"  wrote {symbol}_hourly.csv and charts")

    write_csv(out_dir / "overall_summary.csv", summaries)
    write_csv(out_dir / "all_symbols_hourly.csv", all_hourly)
    print(f"Done. Wrote outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
