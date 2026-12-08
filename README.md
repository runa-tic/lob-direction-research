# LOB Direction Research

Research repo for **short-horizon limit-order-book direction prediction** on
crypto perpetual futures: a CNN-LSTM over multi-venue order-book + trade-flow
features, evaluated **cost-aware** (fee-adjusted expected PnL, day-based forward
holdout), with a verified classical OFI baseline for comparison. Continues my
bachelor's thesis work (spot LOB, cross-asset transfer) toward a write-up.

The headline finding so far: the model learns a **real, out-of-sample-generalizing
directional edge — but one that is ~3× too small to clear retail taker fees** at a
10s horizon. See [Findings](#findings-to-date).

### At a glance

| Question | Answer (measured, ~30 h of BTC/ETH/SOL perps on Binance, MEXC, Hyperliquid) |
|---|---|
| Is there a directional signal? | Yes. Win 1.3% vs loss 0.6% ungated, and it holds on a fully unseen day (3.1% vs 1.8%). |
| Is it tradable as a taker? | No. Gross edge plateaus at ~1.5 bp per trade with confidence gating, against a 4.4 bp round-trip fee. |
| Does trade-flow data help? | Modestly: +10–15% gross per trade at conviction, still ~3.3× short of the fee. |
| Do wider labels (longer horizon, bigger moves) fix it? | No. Per-trade edge shrinks and goes negative at 60s/15bp. |
| Does one venue lead the others? | No. The apparent 200–800 ms lead is per-venue feed latency; on exchange timestamps all lags collapse to 0 ms. |
| What's the honest use for it? | An execution-timing / veto filter inside a composite, not a standalone trigger. |

Two methodological results carry beyond this dataset: a fee-aware selection metric
silently turns into a trade-rate minimizer once the edge is far below the fee
([Metrics](#metrics)), and any multi-venue timing study on self-collected data has to
state its clock and per-venue feed delays ([finding 6](#findings-to-date)).

---

## Layout

```
model/        train_cnn_lstm.py        # CNN-LSTM, LOBDataset, compute_trade_metrics
tools/        retrain.py               # high-level training wrapper (auto-names ckpts)
              tau_sweep.py             # confidence-threshold (tau) gating sweep
              label_geom_sweep.sh      # horizon x deadband diagonal driver
              leadlag_scout.py         # cross-venue lead-lag probe (CPU, read-only)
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

**Input-pipeline switches.** `--feature-scale`, `--trade-clock` and `--trade-delay-ms`
are taken by the trainer, `retrain.py` and `tau_sweep.py`, and a sweep must repeat
the values its checkpoint was trained with. `--flip-spec`, `--seed` and `--min-delta`
are training-side only (trainer and `retrain.py`).

| switch | default | what it does |
|---|---|---|
| `--feature-scale raw\|bp` | `raw` | `bp` expresses price offsets, spread, microprice, vol, ema, funding, oi, mark and trade_vwap in basis points and computes them in float64. Under `raw` those channels are fractions of 1e-7 to 1e-4 next to size and imbalance channels of order 1, and at a price near 1e5 float32 rounding is a visible part of the top-of-book values. |
| `--flip-spec fixed\|legacy` | `fixed` | Which features the bid-ask flip augmentation mirrors. `legacy` leaves microprice, ema and rsi unflipped while the label flips. |
| `--trade-clock local\|event` | `local` | `event` re-times the trade tape to exchange time plus `--trade-delay-ms` (no default; one number, or `venue:ms,...` where an unnamed venue keeps the local clock), for tapes that were polled in batches. An emulation, free of look-ahead only if the delay is at least the real feed latency. |
| `--seed`, `--min-delta` | `42`, `1e-6` | Passed through by `retrain.py`; non-default seeds and variants get their own checkpoint name. |

Every result reported in this README was produced before these switches existed.
To train the same way now, pass `--flip-spec legacy`; `--feature-scale raw` and
`--trade-clock local` are the defaults.
New checkpoints store their input config, and `tau_sweep.py` refuses to evaluate
a checkpoint with arguments that disagree with it; a checkpoint without a stored
config is treated as `raw` / `local`.

**Tests** (synthetic books, no recordings needed):

```
python -m pytest tests -q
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

> ⚠️ **`cost_epnl` is only a quality metric while gross is comparable to the fee term.**
> Once `pnl_bp` ≪ `trade_rate × fee_bp` (here: 20–100× smaller), the fee term dominates
> and ranking by `cost_epnl` becomes *exactly* ranking by inverse `trade_rate` — its
> optimum is the do-nothing model. An unfloored run walked 26 epochs from trade_rate
> 0.387 to 0.026 with `cost_epnl` "improving" the whole way, selecting epochs with
> win/loss ratios below 1.0. Use `--min-trades-frac` (0.05 default in the sweep) to
> disqualify inactive epochs — but note the optimum then sits just above the floor, so
> **the floor is a selection knob** and must be held constant across compared runs.
>
> Known related defect: `best_score` initializes to `-1.0`, the same value used for
> floor rejection, making −1.0 an absolute selection threshold; a run that never clears
> it selects nothing, stops after exactly `--early-stop` epochs, and leaves
> `best_state: None` — after which `tau_sweep.py` silently falls back to last-epoch
> weights. Initialize to `-inf` with a distinct rejection sentinel to fix.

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
5. **Label geometry — widening labels makes it worse, not better.** Swept horizon ×
   deadband and tau-swept each cell on the unseen day. Gross-per-trade (`pnl_bp /
   trade_rate`, the number that must beat the 4.4 bp fee):

   | geometry | @ τ=0 | @ max τ | vs fee |
   |---|---|---|---|
   | 10s / 5bp | 0.38 bp | ~1.5 bp **rising** | ~3× short |
   | 30s / 10bp | 0.130 bp | 0.100 bp falling | 34–44× short |
   | 60s / 15bp | −0.0014 bp | −0.041 bp | **negative gross** |
   | 120s / 25bp | 0.159 bp | 0.089 bp falling | ~28–49× short |

   Targeting bigger moves *shrinks* per-trade edge, and conviction gating — the one
   lever that worked at 10s/5bp — inverts everywhere else. Directional skill is not
   the problem: 30s/10bp posts a 3.0 out-of-sample win/loss ratio against the
   baseline's 1.7. The driver is in-deadband "neutral" trades, which bleed and grow
   more numerous as the deadband widens. At wide labels win/loss ratio and P&L
   decouple entirely (epochs at 23:1 and 29:1 with *negative* gross).

   *Caveats:* checkpoints were selected by `cost_epnl`, which degenerates into a
   trade-rate minimizer when nothing is near the fee (see Metrics). The 120s/25bp
   row is weakest — its validation split contained zero "up" labels, so nothing was
   selected and the curve ran on last-epoch weights; it is also input-starved at
   ts=300.

6. **Cross-venue lead–lag is a feed-latency artifact.** Aligned on the local receive
   clock, binance appeared to lead mexc by 200 ms and hyperliquid by 800 ms
   (internally consistent: 800 − 200 = 600 = the measured mexc→hyperliquid lead),
   and adding binance's past return lifted OOS R² on hyperliquid's forward 1 s
   return from 0.017 to 0.171. But per-venue feed delay — `median(receive_ts −
   event_ts)` — is binance 371 ms, mexc 476 ms, hyperliquid 838 ms: the *same*
   rank order and magnitude. Re-aligned on exchange-stamped `event_ts`, **all
   three peaks collapse to 0 ms** with high contemporaneous correlation (0.89
   binance–mexc). The venues move together; one feed simply arrives first.

   With a correct baseline — the target venue's own past return **and its own
   OBI**, since own OBI alone lifts hyperliquid's baseline R² from 0.009 to 0.101 —
   genuine cross-venue information is **+0.008 to +0.012 R²**, only for the
   slowest venue, and ~0 for predicting binance from anything.

   Methodological point worth carrying: any multi-venue timing study on
   self-collected data must state which clock it aligned on and its per-venue feed
   delays, or its lag estimates are unfalsifiable. Reproduce with
   `tools/leadlag_scout.py --clock timestamp|event_ts`.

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

Both of the escape routes this project had left are now closed by measurement rather
than assumption: label geometry (finding 5) and cross-venue lead–lag (finding 6). What
remains:

- Write up. The methodological findings — cost-aware selection degenerating into a
  trade-rate minimizer, and lead–lag as a clock artifact — are arguably more portable
  than the sub-cost result itself, which becomes the case study.
- If the signal is pursued further, the surviving role is the one finding 2 points at:
  a **feature / execution-timing filter** inside a composite, not a standalone trigger.
- Own-book OBI turned out to be a much stronger short-horizon predictor than assumed
  (finding 6) — worth a dedicated look, since it is already an input feature but has
  never been isolated.
