"""Retrain wrapper — constructs the train_cnn_lstm.py command from a few high-level
flags, so iterating on horizon / deadband / asset / venue mix is one line and
doesn't drift between experiments.

Run from anywhere; resolves the thesis script via THESIS_DIR and the recordings
via this repo's services/inference/recordings.

Example (the run we agreed on — SOL pool across 3 venues, 30s × 10bp, ground zero):

    python tools/retrain.py \\
        --asset SOL \\
        --venues binance,mexc,hyperliquid \\
        --horizon-ms 30000 --deadband-bp 10 \\
        --levels 20 --time-steps 300

Switching horizon for the next experiment is one flag:

    python tools/retrain.py --asset SOL --venues binance,mexc,hyperliquid \\
        --horizon-ms 60000 --deadband-bp 15

Add `--resume-ckpt h1_pooled_l10_ts100.ckpt` if you ever want fine-tune mode
(only valid when --levels and --time-steps match the checkpoint).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Repo path contains non-ASCII (Cyrillic user dir); default Windows console
# (cp1252) would crash any print() that includes it. Force UTF-8 stdout.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- experiment design ---
    p.add_argument("--asset", default="SOL",
                   help="Base coin (BTC/ETH/SOL/...). Single asset for per-asset training. "
                        "Use --assets for multi-asset pooling.")
    p.add_argument("--assets", default=None,
                   help="Comma-list of bases for pooled training across assets, e.g. BTC,ETH,SOL. "
                        "Overrides --asset.")
    p.add_argument("--venues", default="binance,mexc,hyperliquid",
                   help="Comma-list of venues. CSVs from each venue are pooled.")
    p.add_argument("--date", default="20260526",
                   help="UTC date stamp on the recordings filename (YYYYMMDD).")
    p.add_argument("--dates", default=None,
                   help="Comma-list of UTC date stamps to POOL into the training set, "
                        "e.g. 20260526,20260529. Unions each date's asset x venue CSVs. "
                        "Overrides --date. The val tail (last 1-train_frac per file) is "
                        "still taken per-file, so the tau approach is unchanged.")
    p.add_argument("--val-dates", default=None,
                   help="Comma-list of date stamps (YYYYMMDD) for a forward "
                        "validation holdout. When set, the --date recordings train "
                        "and these dates validate (date-based walk-forward). Passed "
                        "to train_cnn_lstm.py as --val-csvs.")

    # --- model / labelling ---
    p.add_argument("--levels", type=int, default=20)
    p.add_argument("--time-steps", type=int, default=300, help="LOB window length (in 100ms ticks).")
    p.add_argument("--time-step-ms", type=int, default=100)
    p.add_argument("--horizon-ms", type=int, default=30000)
    p.add_argument("--deadband-bp", type=float, default=10.0)
    p.add_argument("--price-norm", default="mid", choices=["mid", "none"])
    p.add_argument("--volume-norm", default="log", choices=["log", "zscore", "none"])
    # Perp-native aux signals (funding,oi,mark) included by default here — our
    # recordings always carry them. Direct train_cnn_lstm.py runs keep the leaner
    # default (no aux) so thesis spot backtests don't error on missing columns.
    p.add_argument("--features",
                   default="spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark")

    # --- training ---
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--early-stop", type=int, default=5)
    p.add_argument("--early-stop-metric", default="epnl",
                   choices=["epnl", "win_rate", "cost_epnl"])
    p.add_argument("--fee-bp", type=float, default=4.4,
                   help="Round-trip taker fee in bp, used by the cost_epnl metric.")
    p.add_argument("--min-trades-frac", type=float, default=0.0,
                   help="Floor on val trade_rate for an epoch to be eligible for selection. "
                        "Needed with --early-stop-metric cost_epnl: when nothing clears the fee, "
                        "cost_epnl = pnl_bp - trade_rate*fee_bp is dominated by the fee term "
                        "(20-100x larger here), so ranking by it is identical to ranking by "
                        "inverse trade_rate and its optimum is the do-nothing model. Observed "
                        "2026-08-05: 26 epochs walked trade_rate 0.387 -> 0.026 with cost_epnl "
                        "'improving' monotonically to -0.109 while gross fell 0.089 -> 0.003bp. "
                        "A floor (~0.05) disqualifies those epochs. 0.0 = off (trainer default).")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed passed to the trainer. Run several to see how much "
                        "of a difference between two variants is initialisation noise.")
    p.add_argument("--min-delta", type=float, default=1e-6,
                   help="Smallest gain in the selection metric that counts as a new best epoch.")
    p.add_argument("--feature-scale", default="raw", choices=["raw", "bp"],
                   help="'bp' puts the relative-price channels in basis points (float64 "
                        "arithmetic). 'raw' is the scale of every earlier checkpoint.")
    p.add_argument("--flip-spec", default="fixed", choices=["fixed", "legacy"],
                   help="'legacy' reproduces the flip augmentation of earlier runs, which "
                        "left microprice, ema and rsi unflipped.")
    p.add_argument("--trade-clock", default="local", choices=["local", "event"],
                   help="'event' re-times the trade tape to exchange time plus --trade-delay-ms.")
    p.add_argument("--trade-delay-ms", default=None,
                   help="Feed delay for --trade-clock event: one number or 'venue:ms,...'.")
    p.add_argument("--no-augment", action="store_true", help="Disable bid-ask flip augmentation.")
    p.add_argument("--no-prior-init", action="store_true",
                   help="Skip log-prior init of the output bias (default initializes — recommended).")

    # --- optional resume ---
    p.add_argument("--resume-ckpt", default=None,
                   help="Optional checkpoint to fine-tune from. Must match --levels and --time-steps.")

    # --- paths ---
    p.add_argument("--thesis-dir", default=os.environ.get("THESIS_DIR", str(Path(__file__).resolve().parent.parent / "model")),
                   help="Dir containing train_cnn_lstm.py (default: <repo>/model).")
    p.add_argument("--recordings", default=None, help="Override the recordings dir (default: <repo>/services/inference/recordings).")
    p.add_argument("--ckpt-dir", default=None, help="Where to save the new checkpoint (default: --thesis-dir).")
    p.add_argument("--tag", default=None,
                   help="Optional suffix appended to the auto checkpoint name (e.g. 'tf' for a "
                        "trade-flow variant), so it doesn't clobber an otherwise identically-named run.")
    p.add_argument("--dry-run", action="store_true", help="Print the command without invoking it.")

    args = p.parse_args()

    # Resolve recordings dir (default: relative to this script: ../services/inference/recordings).
    if args.recordings:
        rec = Path(args.recordings)
    else:
        rec = Path(__file__).resolve().parent.parent / "services" / "inference" / "recordings"
    if not rec.is_dir():
        sys.exit(f"Recordings dir not found: {rec}")

    # Build the asset × venue CSV list.
    assets = [a.strip().upper() for a in (args.assets or args.asset).split(",") if a.strip()]
    venues = [v.strip().lower() for v in args.venues.split(",") if v.strip()]

    def build_csvs(date: str) -> tuple[list[Path], list[str]]:
        """Return (existing CSVs, missing paths) for one date stamp across all
        asset × venue combinations. File naming matches services/inference/live.py:
          {venue_tag}_{symbol_tag}_{date}.csv
        where venue_tag = venue.replace("-",""), symbol_tag = "{BASE}USDPERP"."""
        found: list[Path] = []
        absent: list[str] = []
        for venue in venues:
            venue_tag = venue.replace("-", "")
            for base in assets:
                sym_tag = f"{base}USDPERP"
                path = rec / f"{venue_tag}_{sym_tag}_{date}.csv"
                if path.is_file():
                    found.append(path)
                else:
                    absent.append(str(path))
        return found, absent

    # Training set: one or more dates, pooled. --dates (comma-list) overrides --date.
    train_dates = [d.strip() for d in args.dates.split(",") if d.strip()] if args.dates else [args.date]
    csv_paths: list[Path] = []
    missing: list[str] = []
    for tdate in train_dates:
        found, absent = build_csvs(tdate)
        csv_paths.extend(found)
        missing.extend(absent)
    if not csv_paths:
        sys.exit(f"No matching CSVs found under {rec}.\nLooked for:\n  " + "\n  ".join(missing))
    if missing:
        print("[retrain] heads-up: these files are missing and will be skipped:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)

    # Optional forward (date-based) validation holdout.
    val_csv_paths: list[Path] = []
    if args.val_dates:
        for vdate in (d.strip() for d in args.val_dates.split(",") if d.strip()):
            found, absent = build_csvs(vdate)
            val_csv_paths.extend(found)
            for m in absent:
                print(f"[retrain] val heads-up: missing (skipped): {m}", file=sys.stderr)
        if not val_csv_paths:
            sys.exit(f"--val-dates set but no matching CSVs found under {rec}.")

    # Auto-name the checkpoint so experiments don't clobber each other.
    asset_tag = "+".join(assets).lower() if len(assets) > 1 else assets[0].lower()
    venue_tag = "+".join(v.replace("-", "") for v in venues)
    h_s = args.horizon_ms // 1000
    # Multi-date pools get a date-span suffix so they don't clobber single-day ckpts.
    date_tag = f"_{len(train_dates)}d{train_dates[0]}-{train_dates[-1]}" if len(train_dates) > 1 else ""
    tag_suffix = f"_{args.tag}" if args.tag else ""
    # Non-default pipeline variants and seeds get their own file, so a seed sweep or
    # a raw-vs-bp A/B cannot overwrite one another. Default runs keep the old name.
    variant = ""
    if args.feature_scale != "raw":
        variant += f"_{args.feature_scale}"
    if args.trade_clock != "local":
        variant += "_evt"
    if args.flip_spec != "fixed":
        variant += f"_flip{args.flip_spec}"
    if args.seed != 42:
        variant += f"_s{args.seed}"
    ckpt_name = (
        f"pool_{asset_tag}_{venue_tag}_perp_"
        f"{h_s}s_{args.deadband_bp:.0f}bp_l{args.levels}_ts{args.time_steps}"
        f"{date_tag}{variant}{tag_suffix}.ckpt"
    )
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else Path(args.thesis_dir)
    ckpt_path = ckpt_dir / ckpt_name

    # Compose the underlying command. We invoke the thesis script in-place so
    # there's exactly one source of truth for training logic.
    train_script = Path(args.thesis_dir) / "train_cnn_lstm.py"
    if not train_script.is_file():
        sys.exit(f"train_cnn_lstm.py not found at {train_script}. Set --thesis-dir.")

    cmd = [
        sys.executable, str(train_script),
        "--train-csvs", ",".join(str(p) for p in csv_paths),
        "--levels", str(args.levels),
        "--time-steps", str(args.time_steps),
        "--time-step-ms", str(args.time_step_ms),
        "--horizon-ms", str(args.horizon_ms),
        "--deadband-bp", str(args.deadband_bp),
        "--price-norm", args.price_norm,
        "--volume-norm", args.volume_norm,
        "--features", args.features,
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--train-frac", str(args.train_frac),
        "--early-stop", str(args.early_stop),
        "--early-stop-metric", args.early_stop_metric,
        "--fee-bp", str(args.fee_bp),
        "--min-trades-frac", str(args.min_trades_frac),
        "--seed", str(args.seed),
        "--min-delta", str(args.min_delta),
        "--feature-scale", args.feature_scale,
        "--flip-spec", args.flip_spec,
        "--trade-clock", args.trade_clock,
        "--save-ckpt", str(ckpt_path),
    ]
    if args.trade_delay_ms:
        cmd.extend(["--trade-delay-ms", str(args.trade_delay_ms)])
    if val_csv_paths:
        cmd.extend(["--val-csvs", ",".join(str(p) for p in val_csv_paths)])
    if not args.no_augment:
        cmd.append("--augment")
    if not args.no_prior_init:
        cmd.append("--prior-init")
    if args.resume_ckpt:
        cmd.extend(["--resume-ckpt", args.resume_ckpt])

    print("=" * 70)
    print(f"asset(s)    : {assets}")
    print(f"venues      : {venues}")
    print(f"train dates : {train_dates}  ({len(train_dates)} day(s) pooled)")
    print(f"csv files   : {len(csv_paths)} matched")
    for c in csv_paths:
        print(f"  - {c}")
    if val_csv_paths:
        print(f"val holdout : {len(val_csv_paths)} files from dates {args.val_dates}")
        for c in val_csv_paths:
            print(f"  - {c}")
    print(f"horizon     : {h_s}s   deadband: {args.deadband_bp}bp")
    print(f"selection   : {args.early_stop_metric}  fee={args.fee_bp}bp  "
          f"min_trades_frac={args.min_trades_frac}"
          f"{'  <-- NO FLOOR: cost_epnl will favour inactivity' if args.min_trades_frac <= 0 and args.early_stop_metric == 'cost_epnl' else ''}")
    print(f"levels x ts : {args.levels} x {args.time_steps}  (= {args.time_steps * args.time_step_ms / 1000:.1f}s LOB window)")
    print(f"checkpoint  : {ckpt_path}")
    print(f"resume from : {args.resume_ckpt or '<ground zero>'}")
    print("=" * 70)

    if args.dry_run:
        print("\n[retrain] --dry-run set, command would have been:")
        print(" \\\n  ".join(cmd))
        return 0

    # Stream child output directly to the console (training progress, etc.).
    # Force UTF-8 in the child too — Cyrillic paths in print() crash the default
    # Windows console codec (cp1252) otherwise, even when stdout is redirected
    # to a file (Python picks the encoding from the locale, not the destination).
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    print("[retrain] launching training...\n")
    try:
        return subprocess.call(cmd, cwd=args.thesis_dir, env=env)
    except KeyboardInterrupt:
        print("\n[retrain] interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
