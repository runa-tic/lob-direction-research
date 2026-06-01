#!/usr/bin/env python3
"""Summarize H1 experiment logs into a compact CSV-style table."""

import argparse
import re
from pathlib import Path


BEST_RE = re.compile(
    r"epoch=(?P<epoch>\d+) loss=(?P<loss>[-0-9.]+) "
    r"val_acc=(?P<val_acc>[-0-9.]+) val_f1=(?P<val_f1>[-0-9.]+)"
)
TRADE_RE = re.compile(
    r"trades: total=(?P<trades>\d+) wins=(?P<wins>\d+) losses=(?P<losses>\d+) "
    r"wl=(?P<wl>[-0-9.inf]+) neutral=(?P<neutral>\d+) no_trade=(?P<no_trade>\d+) "
    r"win_rate=(?P<win_rate>[-0-9.]+) loss_rate=(?P<loss_rate>[-0-9.]+) "
    r"trade_rate=(?P<trade_rate>[-0-9.]+) epnl=(?P<epnl>[-0-9.]+)"
)
TEST_TRADE_RE = re.compile(
    r"test trades: total=(?P<trades>\d+) wins=(?P<wins>\d+) losses=(?P<losses>\d+) "
    r"wl=(?P<wl>[-0-9.inf]+) neutral=(?P<neutral>\d+) no_trade=(?P<no_trade>\d+) "
    r"win_rate=(?P<win_rate>[-0-9.]+) loss_rate=(?P<loss_rate>[-0-9.]+) "
    r"trade_rate=(?P<trade_rate>[-0-9.]+) epnl=(?P<epnl>[-0-9.]+)"
)


def parse_log(path: Path):
    current_epoch = None
    best = None
    test = None
    for line in path.read_text(errors="replace").splitlines():
        m = BEST_RE.search(line)
        if m:
            current_epoch = int(m.group("epoch"))
            continue
        m = TRADE_RE.search(line)
        if m and current_epoch is not None:
            row = {k: v for k, v in m.groupdict().items()}
            row["epoch"] = current_epoch
            row["epnl"] = float(row["epnl"])
            if best is None or row["epnl"] > best["epnl"]:
                best = row
            continue
        m = TEST_TRADE_RE.search(line)
        if m:
            test = {k: v for k, v in m.groupdict().items()}
            test["epnl"] = float(test["epnl"])
    return best, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="*", default=sorted(Path(".").glob("h1_*_l10_ts100.log")))
    args = p.parse_args()

    print("log,best_epoch,best_val_epnl,best_val_trade_rate,best_val_win_rate,test_epnl,test_trade_rate,test_win_rate")
    for item in args.logs:
        path = Path(item)
        best, test = parse_log(path)
        if best is None:
            print(f"{path.name},,,,,,,")
            continue
        print(
            ",".join(
                [
                    path.name,
                    str(best["epoch"]),
                    f"{best['epnl']:.4f}",
                    best["trade_rate"],
                    best["win_rate"],
                    "" if test is None else f"{test['epnl']:.4f}",
                    "" if test is None else test["trade_rate"],
                    "" if test is None else test["win_rate"],
                ]
            )
        )


if __name__ == "__main__":
    main()
