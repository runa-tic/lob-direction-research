# LOB Direction Research

Research repo for **short-horizon limit-order-book direction prediction** on
crypto perpetual futures: a CNN-LSTM over multi-venue order-book + trade-flow
features, evaluated **cost-aware** (fee-adjusted expected PnL, day-based forward
holdout), with a verified classical OFI baseline for comparison. Continues my
bachelor's thesis work (spot LOB, cross-asset transfer) toward a write-up.

The headline finding so far: the model learns a **real, out-of-sample-generalizing
directional edge — but one that is ~3× too small to clear retail taker fees** at a
10s horizon. See [Findings](#findings-to-date).

---

## Layout

```
model/        train_cnn_lstm.py        # CNN-LSTM, LOBDataset, compute_trade_metrics
tools/        retrain.py               # high-level training wrapper (auto-names ckpts)
              tau_sweep.py             # confidence-threshold (tau) gating sweep
              label_geom_sweep.sh      # horizon x deadband diagonal driver
              lob_collector.py         # standalone multi-venue recorder
baselines/    ofi_baseline.py          # Cont-Kukanov-Stoikov OFI baseline, self-verifying
analysis/     eval_ckpt_split.py, plot_training_trajectory.py, audit*.py, ...
checkpoints/  pool_*.ckpt              # trained artifacts (git-ignored)
services/inference/recordings/         # recorded CSV data, ~8 GB (git-ignored)
```

Data is recorded by `tools/lob_collector.py` (REST snapshot + WebSocket diff
depth per venue, plus trade tape, funding, OI and mark price); live inference /
paper trading happens in a separate private dashboard project and is out of
scope here.

## Setup

```
pip install -r requirements.txt
```

(PyTorch with CUDA recommended for training; set `LOB_PY` to point the tool
wrappers at a specific interpreter. If your checkout path contains non-ASCII
characters, run with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`.)

The tools default to repo-relative paths: `--thesis-dir` → `model/`, recordings →
`services/inference/recordings/`. So commands below work from the repo root.

## Pipeline & key commands

**Train** (pooled across assets × venues × dates; auto-names the checkpoint):

```
python tools/retrain.py \
  --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid \
  --dates 20260526,20260529 --horizon-ms 10000 --deadband-bp 5 \
  --levels 20 --time-steps 300 --epochs 40 --early-stop 5 \
  --early-stop-metric cost_epnl \
  --features spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark,trade_imb,trade_vol,trade_vwap \
  --ckpt-dir checkpoints --tag tfCE
```

**Confidence-threshold (tau) sweep** on a checkpoint (val tail, or a forward day):

```
python tools/tau_sweep.py \
  --ckpt checkpoints/<name>.ckpt --assets BTC,ETH,SOL \
  --venues binance,mexc,hyperliquid --date 20260530 --eval-full \
  --horizon-ms 10000 --deadband-bp 5 --levels 20 --time-steps 300 \
  --features <same as training> --fee-bp 4.4 --taus 0,0.5,0.6,0.7,0.8
```

**Label-geometry diagonal** (one model per horizon×deadband cell, then sweep each):

```
bash tools/label_geom_sweep.sh
```

**OFI baseline** (Cont–Kukanov–Stoikov order-flow imbalance; verifies itself via
the contemporaneous-regression signature, then scores forward prediction under
the same cost-aware metric as the CNN-LSTM):

```
python baselines/ofi_baseline.py \
  --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid \
  --train-dates 20260526,20260529 --holdout-date 20260530 \
  --levels 10 --ofi-window-ms 1000 --horizon-ms 10000 --deadband-bp 5 --fee-bp 4.4
```

## Data

3 perp venues × 3 assets (BTC/ETH/SOL), 100 ms book snapshots (20 levels each side)
+ full trade tape + funding/OI/mark. File naming: `{venue}_{BASE}USDPERP_{date}.csv`
and `{venue}_{BASE}USDPERP_trades_{date}.csv`.

| date (UTC) | span | notes |
|------------|------|-------|
| 20260526 | 15:55–20:18 (~4.4h) | partial; HL joined ~35 min late; 3 orphan venue-less files (unused) |
| 20260529 | 16:03–23:59 (~8h)  | clean; synchronized start; binance lost ~25k rows to early warmup |
| 20260530 | 00:00–16:57 (~17h) | clean UTC-midnight start; collector stopped at 16:57 (no gaps) |

Mid-price cadence (the structural backdrop): the mid moves only every ~0.7–2 s
(median) / ~2.6–5.8 s (mean); ~95–98% of 100 ms snapshots carry an unchanged mid.

## Metrics

- **`pnl_bp`** — gross mean bp per opportunity (no fee): `direction × realized_bp`.
- **`cost_epnl`** — fee-aware net bp per opportunity: `pnl_bp − trade_rate × fee_bp`
  (fee default 4.4 bp = Binance perp taker round-trip). Primary selection metric.
- **`epnl`** — unitless `trade_rate × (win_rate − loss_rate)`.
- **gross-per-trade** = `pnl_bp / trade_rate` — the number that must beat `fee_bp`
  for a trade to pay for itself.

`--early-stop-metric cost_epnl` is preferred over `epnl`: `epnl` rewards trade
*volume* and selects busy, low-precision epochs; for confidence-gated deployment we
want the high-precision epoch, which `cost_epnl` selects.

## Findings to date

1. **Baseline (10s / 5bp, book-only).** Real directional skill (win 1.3% vs loss
   0.6% at τ=0), but gross ≈ 0.1 bp/opportunity → **sub-cost** vs 4.4 bp fee.
2. **Confidence gating saturates.** Raising τ lifts win-rate monotonically
   (1.3% → 27%) and gross-per-trade (0.38 → ~1.5 bp), but **plateaus ~1.5 bp/trade
   (~3× short of the fee)** and runs out of high-conviction samples (τ≥0.9 ≈ empty).
3. **Generalizes out-of-sample.** A 1-day model on a fully unseen day keeps win>loss
   (3.1% vs 1.8%); gross is *higher* OOS than in-sample — no overfitting collapse.
4. **Trade-flow features help, modestly.** Matched `cost_epnl`-selected A/B
   (book vs +`trade_imb/trade_vol/trade_vwap`): tape lifts win-rate and
   gross-per-trade ~10–15% at conviction, lowers loss-rate, and the edge is *larger*
   OOS than in-sample. Still ~3.3× short of the fee. Order flow is real signal but
   not a fix for tradability.
5. **Label geometry (in progress).** Sweeping horizon × deadband (30s/10bp,
   60s/15bp, 120s/25bp) to test whether targeting *bigger* moves grows
   gross-per-trade toward the fee. Central tension: wider deadband → rarer
   directional events → harder to learn.

**Working conclusion:** the signal is genuine and generalizes, but is structurally
~3× too small for retail taker fees at short horizons. Its realistic role is as a
**secondary predictor / execution-timing filter** (the win-rate-rises-with-conviction
behavior is exactly what a veto/timing layer wants), not a standalone trigger.

## Caveats

- Only ~30 hours of data across 3 partial days; results need more days before any
  strong claim. Day-based forward holdout (train 26+29, test 30) is the honest read.
- Single fee assumption (taker 4.4 bp). Maker execution is a *different* strategy
  (passive fills + adverse selection) and would need a fill simulator — not modeled.
- `ts=300` (30s input window) is held fixed; the 120s-horizon cell is input-starved
  and should be re-run with a longer window if it shows promise.

## Next

- Finish the label-geometry sweep; expand the grid only if gross-per-trade trends up.
- If sub-cost holds, pivot to: (a) cross-venue lead–lag (untested, uses existing
  synchronized 3-venue data), and (b) using this signal as a feature/timing filter in
  a composite, rather than squeezing the standalone model further.
