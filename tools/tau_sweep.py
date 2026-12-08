"""Confidence-threshold (tau) sweep for a trained CNN-LSTM LOB checkpoint.

The model emits a 3-class softmax (down/flat/up). At inference we needn't trade
every directional argmax — we can gate on conviction: only trade when the
predicted directional class's probability >= tau, else stand aside (treat as
flat). Higher tau => fewer, higher-conviction trades => lower fee drag. This
sweep finds whether any conviction band clears the round-trip fee.

It reuses the *exact* data pipeline, labelling, and metric from train_cnn_lstm.py
(imported in-place, single source of truth) and reproduces the pooled-training
validation split (last 1-train_frac of each file), so the tau=0 row reproduces
the checkpoint's reported test numbers.

Usage mirrors retrain.py for data selection:

    python tools/tau_sweep.py \\
        --ckpt "C:/.../pool_btc+eth+sol_..._10s_5bp_l20_ts300.ckpt" \\
        --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid --date 20260526 \\
        --horizon-ms 10000 --deadband-bp 5 --levels 20 --time-steps 300 \\
        --features spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark \\
        --fee-bp 4.4 --taus 0,0.4,0.5,0.6,0.7,0.8,0.9

Evaluate on a forward holdout day instead by pointing --date at it (e.g. the
fresh 3-venue 20260529 set) — that's a stronger, truly out-of-sample test.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Repo path is non-ASCII (Cyrillic user dir) — force UTF-8 stdout so prints
# don't crash under the default Windows console codec.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def build_csvs(rec: Path, assets, venues, date):
    """(existing CSVs, missing) for one date across asset x venue, matching
    services/inference/live.py naming: {venue_tag}_{BASE}USDPERP_{date}.csv."""
    found, absent = [], []
    for venue in venues:
        venue_tag = venue.replace("-", "")
        for base in assets:
            path = rec / f"{venue_tag}_{base}USDPERP_{date}.csv"
            (found if path.is_file() else absent).append(path if path.is_file() else str(path))
    return found, absent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="Checkpoint to evaluate.")
    p.add_argument("--use-last-state", action="store_true",
                   help="Use the last-epoch weights instead of the best-by-metric weights.")
    p.add_argument("--taus", default="0,0.4,0.5,0.6,0.7,0.8,0.9",
                   help="Comma-list of confidence thresholds to sweep.")

    # data selection (mirrors retrain.py)
    p.add_argument("--asset", default="SOL")
    p.add_argument("--assets", default=None)
    p.add_argument("--venues", default="binance,mexc,hyperliquid")
    p.add_argument("--date", default="20260526")
    p.add_argument("--recordings", default=None)

    # model / labelling — MUST match how the ckpt was trained
    p.add_argument("--levels", type=int, default=20)
    p.add_argument("--time-steps", type=int, default=300)
    p.add_argument("--time-step-ms", type=int, default=100)
    p.add_argument("--horizon-ms", type=int, default=10000)
    p.add_argument("--deadband-bp", type=float, default=5.0)
    p.add_argument("--price-norm", default="mid", choices=["mid", "none"])
    p.add_argument("--volume-norm", default="log", choices=["log", "zscore", "none"])
    p.add_argument("--features",
                   default="spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark")
    p.add_argument("--trade-window-ms", type=int, default=1000)
    p.add_argument("--feature-scale", default="raw", choices=["raw", "bp"],
                   help="Scale of the relative-price channels the ckpt was trained on. "
                        "Checkpoints saved before this option existed are 'raw'.")
    p.add_argument("--trade-clock", default="local", choices=["local", "event"],
                   help="Trade-tape clock the ckpt was trained on (see train_cnn_lstm.py).")
    p.add_argument("--trade-delay-ms", default=None,
                   help="Feed delay for --trade-clock event: one number or 'venue:ms,...'.")
    p.add_argument("--ignore-ckpt-config", action="store_true",
                   help="Evaluate even if these arguments disagree with the input "
                        "pipeline stored in the checkpoint. The numbers are then "
                        "not a measurement of the trained model.")
    p.add_argument("--fee-bp", type=float, default=4.4)
    p.add_argument("--train-frac", type=float, default=0.7,
                   help="Same split as training; the eval set is the last 1-train_frac of each file.")
    p.add_argument("--eval-full", action="store_true",
                   help="Evaluate on the FULL files instead of just the val tail "
                        "(use only for a separate forward-holdout date).")

    # load_features knobs — defaults copied from train_cnn_lstm.parse_args so the
    # feature/label construction is identical to training.
    p.add_argument("--trim-stale-seconds", type=int, default=60)
    p.add_argument("--vol-window", type=int, default=50)
    p.add_argument("--ema-span", type=int, default=20)
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="Force compute device. 'cpu' avoids contending with a live "
                        "GPU training run (slower but isolated).")

    p.add_argument("--thesis-dir", default=os.environ.get("THESIS_DIR", str(Path(__file__).resolve().parent.parent / "model")),
                   help="Dir containing train_cnn_lstm.py (default: <repo>/model).")
    args = p.parse_args()

    # Import the training module in-place (one source of truth for pipeline/metric).
    thesis_dir = Path(args.thesis_dir)
    if not (thesis_dir / "train_cnn_lstm.py").is_file():
        sys.exit(f"train_cnn_lstm.py not found at {thesis_dir}. Set --thesis-dir.")
    sys.path.insert(0, str(thesis_dir))
    import torch
    from torch.utils.data import DataLoader, ConcatDataset
    import train_cnn_lstm as T

    rec = Path(args.recordings) if args.recordings else \
        Path(__file__).resolve().parent.parent / "services" / "inference" / "recordings"
    if not rec.is_dir():
        sys.exit(f"Recordings dir not found: {rec}")

    assets = [a.strip().upper() for a in (args.assets or args.asset).split(",") if a.strip()]
    venues = [v.strip().lower() for v in args.venues.split(",") if v.strip()]
    csvs, missing = build_csvs(rec, assets, venues, args.date)
    if not csvs:
        sys.exit("No matching CSVs found.\nLooked for:\n  " + "\n  ".join(missing))
    for m in missing:
        print(f"[tau] heads-up: missing (skipped): {m}", file=sys.stderr)

    features = [f.strip() for f in args.features.split(",") if f.strip()]
    horizon_steps = args.horizon_ms // args.time_step_ms

    # Check the input pipeline against the checkpoint before the slow feature load.
    # A checkpoint with no stored config predates --feature-scale / --trade-clock
    # and is read as raw / local, so pointing the new modes at it is refused too.
    ckpt_cfg = torch.load(args.ckpt, map_location="cpu", weights_only=False).get("config")
    diffs = T.config_mismatches(ckpt_cfg, args)
    if ckpt_cfg is None:
        print("[tau] checkpoint stores no input config (saved before it was recorded); "
              "treating it as --feature-scale raw --trade-clock local.", file=sys.stderr)
    if diffs:
        msg = ("[tau] arguments disagree with the checkpoint's input pipeline:\n  "
               + "\n  ".join(diffs))
        if not args.ignore_ckpt_config:
            sys.exit(msg + "\nMatch the arguments to the checkpoint, or pass "
                           "--ignore-ckpt-config to evaluate anyway.")
        print(msg + "\n[tau] --ignore-ckpt-config set: continuing; these numbers do "
                    "not measure the trained model.", file=sys.stderr)

    # Identical feature/label pipeline to training (price_norm=mid, volume_norm=log
    # are stateless, so train_frac here only affects zscore stats — which we don't use).
    items = T.load_multi_features(
        [str(c) for c in csvs], args.levels, args.time_step_ms, args.trim_stale_seconds,
        args.price_norm, args.volume_norm, False, 1e-5, 1e-3, features,
        args.vol_window, args.ema_span, args.rsi_period,
        train_frac=args.train_frac, trade_window_ms=args.trade_window_ms,
        feature_scale=args.feature_scale, trade_clock=args.trade_clock,
        trade_delay_ms=args.trade_delay_ms,
    )

    # Reproduce the pooled-training val split: last 1-train_frac of each file.
    datasets = []
    for feats, mid in items:
        if args.eval_full:
            vf, vm = feats, mid
        else:
            split = int(len(mid) * args.train_frac)
            vf, vm = feats[split:], mid[split:]
        try:
            datasets.append(T.LOBDataset(vf, vm, args.time_steps, horizon_steps, args.deadband_bp))
        except ValueError:
            pass  # file too short after split
    if not datasets:
        sys.exit("No evaluable rows after split — try --eval-full or a longer file.")
    in_channels = items[0][0].shape[1]
    ds = ConcatDataset(datasets)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    # CNNLSTM constructs on CPU fine, but calling .to("cpu") on this CUDA-built
    # torch triggers a cudnn probe in LSTM.flatten_parameters that raises when no
    # GPU is visible. So only move the model for the GPU path; on CPU leave it put.
    model = T.CNNLSTM(args.levels, args.time_steps, in_channels)
    if device == "cuda":
        model = model.to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state_key = "model" if args.use_last_state else "best_state"
    state = ckpt.get(state_key)
    if state is None:
        # Falling back silently here turns "training never selected an epoch"
        # into a plausible-looking table for an unselected model — which is how
        # the 120s/25bp cell was nearly mis-read on 2026-08-06. Say so loudly.
        state = ckpt.get("model")
        if state is not None:
            print(f"[tau] WARNING: checkpoint has no '{state_key}' — falling back to "
                  f"LAST-EPOCH weights (best_epoch={ckpt.get('best_epoch')}, "
                  f"best_score={ckpt.get('best_score')}). No epoch was ever selected; "
                  f"results below describe an UNSELECTED model.", file=sys.stderr)
    if state is None:
        sys.exit(f"Checkpoint has no '{state_key}' (or 'model') weights.")
    model.load_state_dict(state)
    model.eval()

    # One inference pass — collect softmax probs, labels, realized bp.
    probs_all, y_all, d_all = [], [], []
    with torch.no_grad():
        for x, y, d in loader:
            logits = model(x.to(device))
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
            y_all.append(y.numpy())
            d_all.append(d.numpy())
    probs = np.concatenate(probs_all)
    y_true = np.concatenate(y_all)
    realized_bp = np.concatenate(d_all)

    base_pred = probs.argmax(axis=1)                 # raw argmax (tau=0 baseline)
    pred_conf = probs[np.arange(len(probs)), base_pred]  # prob of the predicted class

    print("=" * 96)
    print(f"ckpt        : {args.ckpt}")
    print(f"weights     : {state_key}  best_epoch={ckpt.get('best_epoch')}  "
          f"best_score={ckpt.get('best_score')}")
    print(f"eval set    : {'FULL files' if args.eval_full else f'val tail (last {1-args.train_frac:.0%}/file)'}"
          f"  | {len(csvs)} csvs | {len(y_true):,} samples | in_channels={in_channels}")
    print(f"horizon/db  : {args.horizon_ms//1000}s / {args.deadband_bp}bp   fee={args.fee_bp}bp")
    print("=" * 96)
    hdr = f"{'tau':>5} {'trades':>8} {'trade_rt':>9} {'win_rt':>7} {'loss_rt':>7} " \
          f"{'gross_bp':>9} {'cost_epnl':>10} {'verdict':>9}"
    print(hdr)
    print("-" * 96)

    taus = [float(t) for t in args.taus.split(",") if t.strip() != ""]
    rows = []
    for tau in taus:
        pred = base_pred.copy()
        # Gate: directional preds below conviction tau stand aside (-> flat=1).
        gate = (pred != 1) & (pred_conf < tau)
        pred[gate] = 1
        m = T.compute_trade_metrics(y_true, pred, realized_bp=realized_bp, fee_bp=args.fee_bp)
        verdict = "TRADABLE" if m["cost_epnl"] > 0 else "—"
        rows.append((tau, m))
        print(f"{tau:>5.2f} {m['total_trades']:>8} {m['trade_rate']:>9.4f} "
              f"{m['win_rate']:>7.4f} {m['loss_rate']:>7.4f} {m['pnl_bp']:>9.4f} "
              f"{m['cost_epnl']:>10.4f} {verdict:>9}")

    print("-" * 96)
    best = max(rows, key=lambda r: r[1]["cost_epnl"])
    bt, bm = best
    print(f"best cost_epnl @ tau={bt:.2f}: {bm['cost_epnl']:.4f}bp "
          f"(gross {bm['pnl_bp']:.4f}bp, trade_rate {bm['trade_rate']:.4f}, "
          f"{bm['total_trades']} trades)")
    if bm["cost_epnl"] <= 0:
        print("=> no conviction band clears the fee on this set; signal is sub-cost at these params.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
