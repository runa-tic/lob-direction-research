#!/usr/bin/env python3
"""Evaluate a saved CNN-LSTM checkpoint on a held-out split of a CSV."""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_cnn_lstm import (
    CNNLSTM,
    LOBDataset,
    compute_metrics,
    compute_trade_metrics,
    load_features,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=False)
    p.add_argument("--csvs", default=None, help="Comma-separated CSVs to concatenate after split.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--time-steps", type=int, default=100)
    p.add_argument("--time-step-ms", type=int, default=100)
    p.add_argument("--horizon-ms", type=int, default=10000)
    p.add_argument("--deadband-bp", type=float, default=1.0)
    p.add_argument("--split", type=float, default=0.7, help="Evaluate rows after this fraction.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--price-norm", default="mid", choices=["mid", "none"])
    p.add_argument("--volume-norm", default="log", choices=["log", "zscore", "none"])
    p.add_argument("--trim-stale-seconds", type=int, default=60)
    p.add_argument(
        "--features",
        default="spread,obi,depth_imbalance,microprice,vol,ema,rsi",
    )
    p.add_argument("--vol-window", type=int, default=50)
    p.add_argument("--ema-span", type=int, default=20)
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument("--state", default="best_state", choices=["best_state", "model"])
    return p.parse_args()


def main():
    args = parse_args()
    if not args.csv and not args.csvs:
        raise ValueError("Provide --csv or --csvs.")
    if args.csv and args.csvs:
        raise ValueError("Use --csv or --csvs, not both.")
    feature_list = [f.strip() for f in args.features.split(",") if f.strip()]
    paths = [args.csv] if args.csv else [p.strip() for p in args.csvs.split(",") if p.strip()]
    eval_features_list = []
    eval_mid_list = []
    in_channels = None
    total_rows = 0
    for path in paths:
        features, mid = load_features(
            path,
            args.levels,
            args.time_step_ms,
            args.trim_stale_seconds,
            args.price_norm,
            args.volume_norm,
            False,
            1e-5,
            1e-3,
            feature_list,
            args.vol_window,
            args.ema_span,
            args.rsi_period,
            train_frac=args.split,
        )
        in_channels = features.shape[1]
        split_idx = int(len(mid) * args.split)
        eval_features_list.append(features[split_idx:])
        eval_mid_list.append(mid[split_idx:])
        total_rows += len(mid) - split_idx
    eval_features = np.concatenate(eval_features_list, axis=0)
    eval_mid = np.concatenate(eval_mid_list, axis=0)
    horizon_steps = max(1, int(round(args.horizon_ms / args.time_step_ms)))
    dataset = LOBDataset(
        eval_features,
        eval_mid,
        args.time_steps,
        horizon_steps,
        args.deadband_bp,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt[args.state] if isinstance(ckpt, dict) and args.state in ckpt else ckpt
    model = CNNLSTM(args.levels, args.time_steps, in_channels).to(device)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    ys = []
    ps = []
    with torch.no_grad():
        for x, y, *_ in loader:  # the dataset also yields the realised move
            x = x.to(device)
            preds = torch.argmax(model(x), dim=1).cpu().numpy()
            ps.append(preds)
            ys.append(y.numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    acc, f1, conf = compute_metrics(y_true, y_pred)
    trade = compute_trade_metrics(y_true, y_pred)

    print(f"checkpoint={args.ckpt}")
    if isinstance(ckpt, dict):
        print(
            f"ckpt_epoch={ckpt.get('epoch')} best_epoch={ckpt.get('best_epoch')} "
            f"best_score={ckpt.get('best_score')}"
        )
    print(
        f"eval_split=last_{(1.0 - args.split):.0%} csv_count={len(paths)} rows={total_rows} "
        f"samples={len(dataset)}"
    )
    print(f"acc={acc:.4f} f1={f1:.4f}")
    print("confusion (rows=actual, cols=pred):")
    print(
        pd.DataFrame(
            conf,
            index=["AD", "AF", "AU"],
            columns=["PD", "PF", "PU"],
        ).to_string()
    )
    print(
        "trades:",
        f"total={trade['total_trades']} wins={trade['wins']} "
        f"losses={trade['losses']} wl={trade['wl_ratio']:.2f} "
        f"neutral={trade['neutral']} no_trade={trade['no_trade']} "
        f"win_rate={trade['win_rate']:.4f} "
        f"loss_rate={trade['loss_rate']:.4f} "
        f"trade_rate={trade['trade_rate']:.4f} "
        f"epnl={trade['epnl']:.4f}",
    )


if __name__ == "__main__":
    main()
