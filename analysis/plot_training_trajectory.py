#!/usr/bin/env python3
"""Plot validation learning trajectory from train_cnn_lstm logs."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EPOCH_RE = re.compile(
    r"epoch=(?P<epoch>\d+) loss=(?P<loss>[-0-9.]+) "
    r"val_acc=(?P<val_acc>[-0-9.]+) val_f1=(?P<val_f1>[-0-9.]+)"
)
TRADE_RE = re.compile(
    r"trades: total=(?P<trades>\d+) wins=(?P<wins>\d+) losses=(?P<losses>\d+) "
    r"wl=(?P<wl>[-0-9.inf]+) neutral=(?P<neutral>\d+) no_trade=(?P<no_trade>\d+) "
    r"win_rate=(?P<win_rate>[-0-9.]+) loss_rate=(?P<loss_rate>[-0-9.]+) "
    r"trade_rate=(?P<trade_rate>[-0-9.]+) epnl=(?P<epnl>[-0-9.]+)"
)


def parse_logs(paths):
    rows = []
    current = None
    seen = set()
    for path in paths:
        for line in Path(path).read_text(errors="replace").splitlines():
            m = EPOCH_RE.search(line)
            if m:
                current = {k: float(v) for k, v in m.groupdict().items()}
                current["epoch"] = int(current["epoch"])
                continue
            m = TRADE_RE.search(line)
            if m and current:
                row = dict(current)
                for k, v in m.groupdict().items():
                    row[k] = float("inf") if v == "inf" else float(v)
                # Resume logs may repeat an epoch; keep the latest complete row.
                rows = [r for r in rows if r["epoch"] != row["epoch"]]
                rows.append(row)
                seen.add(row["epoch"])
                current = None
    return pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", nargs="+", required=True)
    p.add_argument("--out", default="btc_training_trajectory.png")
    p.add_argument("--title", default="BTCUSDT Training Trajectory")
    args = p.parse_args()

    df = parse_logs(args.logs)
    if df.empty:
        raise SystemExit("No epoch metrics found.")

    best_idx = df["epnl"].idxmax()
    best_epoch = int(df.loc[best_idx, "epoch"])
    best_epnl = df.loc[best_idx, "epnl"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10), sharex=True)
    fig.subplots_adjust(right=0.78, hspace=0.18, top=0.93)

    axes[0].plot(df["epoch"], df["val_acc"], label="Validation accuracy", color="#4c78a8", lw=2)
    axes[0].plot(df["epoch"], df["val_f1"], label="Macro-F1", color="#f58518", lw=2)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)

    axes[1].plot(df["epoch"], df["epnl"], label="ePNL", color="#54a24b", lw=2.3)
    axes[1].axvline(best_epoch, color="#333333", ls="--", lw=1.3)
    axes[1].scatter([best_epoch], [best_epnl], color="#d62728", zorder=3)
    axes[1].annotate(
        f"best epoch {best_epoch}\nePNL={best_epnl:.4f}",
        xy=(best_epoch, best_epnl),
        xytext=(best_epoch + 1, best_epnl),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=10,
    )
    axes[1].set_ylabel("ePNL")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)

    axes[2].plot(df["epoch"], df["trade_rate"], label="Trade rate", color="#e45756", lw=2)
    axes[2].plot(df["epoch"], df["win_rate"], label="Win rate", color="#72b7b2", lw=2)
    axes[2].plot(df["epoch"], df["loss_rate"], label="Loss rate", color="#b279a2", lw=2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Rate")
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)

    fig.suptitle(args.title, fontsize=16, fontweight="bold")
    fig.savefig(args.out, dpi=180)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
