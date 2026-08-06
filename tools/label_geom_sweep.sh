#!/usr/bin/env bash
# Label-geometry diagonal sweep: train one model per (horizon, deadband) cell
# (labels change per cell, so each needs its own training run), then tau-sweep
# it on the Day-3 forward holdout (20260530, unseen by the 2-day pool).
#
# Carries forward the two validated choices: trade-flow features ON (+~15%) and
# cost_epnl early-stop selection (gating-aligned, picks the high-precision epoch).
# Input window held at ts=300 (30s) to control compute — the 120s cell is
# input-starved and should be re-run with a longer ts if it shows promise.
#
# NOT using `set -e`: a failed cell shouldn't kill the rest of the sweep.

# Interpreter: LOB_PY wins; otherwise fall back to the shared CUDA venv from the
# thesis install (no separate torch install here), then to whatever `python` is on
# PATH. Resolved via $HOME rather than a hardcoded absolute path — this box's home
# is non-ASCII, and a literal breaks when re-encoded through a non-UTF-8 codepage.
PY="${LOB_PY:-}"
if [ -z "$PY" ]; then
  for cand in "$HOME/Desktop/projects/thesis/.venv-cuda/Scripts/python.exe" \
              "$HOME/Desktop/thesis/.venv-cuda/Scripts/python.exe" \
              "python"; do
    if [ -x "$cand" ] || command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
  done
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this script lives in tools/)
CKDIR="$ROOT/checkpoints"
cd "$ROOT" || exit 1

# Single-instance lock. Two concurrent sweeps train the same cells into the SAME
# checkpoint path and interleave into the same log — 2026-08-05 had two trees
# racing on one 8GB GPU before it was caught. mkdir is atomic, so it's a safe
# lock primitive. Stale lock after a crash: rm -rf .sweep.lock
LOCK="$ROOT/.sweep.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "### ABORT: another sweep holds $LOCK (pid $(cat "$LOCK/pid" 2>/dev/null || echo '?'))." >&2
  echo "### If that run is dead, remove it with: rm -rf '$LOCK'" >&2
  exit 1
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT INT TERM
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
echo "### interpreter: $PY"

# A checkpoint counts as DONE only if it carries best_metrics — an interrupted run
# leaves a file behind with best_metrics=None (this is how the first sweep attempt
# died, one epoch into cell 1), and skipping on mere file existence would silently
# sweep untrained weights. Set FORCE_RETRAIN=1 to retrain every cell regardless.
ckpt_is_complete() {
  [ -f "$1" ] || return 1
  [ "${FORCE_RETRAIN:-0}" = "1" ] && return 1
  "$PY" - "$1" <<'PYEOF' >/dev/null 2>&1
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sys.exit(0 if c.get("best_metrics") else 1)
PYEOF
}

TFF="spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark,trade_imb,trade_vol,trade_vwap"
TAUS="0,0.5,0.6,0.65,0.7,0.75,0.8,0.85"
CELLS="30000:10 60000:15 120000:25"   # horizon_ms:deadband_bp

# Floor on val trade_rate for an epoch to be selectable. REQUIRED alongside
# cost_epnl selection: with nothing near the fee, cost_epnl is dominated by the
# -trade_rate*fee term, so it ranks epochs purely by inactivity and converges on
# the do-nothing model. The 2026-08-05 unfloored run demonstrated it over 26
# epochs (trade_rate 0.387 -> 0.026, cost_epnl -1.61 -> -0.11, gross 0.089 ->
# 0.003bp, win/loss below 1.0 at the "best" epochs) — see
# logs/label_geom_sweep_NOFLOOR_degenerate.log.
MIN_TRADES_FRAC="${MIN_TRADES_FRAC:-0.05}"

for cell in $CELLS; do
  H="${cell%%:*}"; D="${cell##*:}"; HS=$((H/1000))
  CK="$CKDIR/pool_btc+eth+sol_binance+mexc+hyperliquid_perp_${HS}s_${D}bp_l20_ts300_2d20260526-20260529_tfCE.ckpt"
  if ckpt_is_complete "$CK"; then
    echo "######### CELL ${HS}s / ${D}bp -- TRAIN SKIPPED (complete ckpt present) #########"
  else
    echo "######### CELL ${HS}s / ${D}bp -- TRAIN [$(date -u +%H:%M:%S)Z] #########"
    "$PY" tools/retrain.py --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid \
      --dates 20260526,20260529 --horizon-ms "$H" --deadband-bp "$D" \
      --levels 20 --time-steps 300 --epochs 40 --early-stop 5 \
      --early-stop-metric cost_epnl --min-trades-frac "$MIN_TRADES_FRAC" \
      --features "$TFF" --tag tfCE --ckpt-dir "$CKDIR"
  fi
  if [ ! -f "$CK" ]; then
    echo "######### CELL ${HS}s / ${D}bp -- SWEEP SKIPPED (no checkpoint; training failed) #########"
    continue
  fi
  echo "######### CELL ${HS}s / ${D}bp -- SWEEP (day3 holdout) [$(date -u +%H:%M:%S)Z] #########"
  "$PY" tools/tau_sweep.py --ckpt "$CK" --assets BTC,ETH,SOL \
    --venues binance,mexc,hyperliquid --date 20260530 --eval-full \
    --horizon-ms "$H" --deadband-bp "$D" --levels 20 --time-steps 300 \
    --features "$TFF" --fee-bp 4.4 --taus "$TAUS"
  echo "######### CELL ${HS}s / ${D}bp -- DONE #########"
done
echo "######### LABEL_GEOM_SWEEP_DONE #########"
