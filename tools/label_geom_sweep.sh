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

# Shared CUDA venv from the Lucentis/thesis install (no separate torch install here).
PY="${LOB_PY:-C:/Users/Администратор/Desktop/thesis/.venv-cuda/Scripts/python.exe}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this script lives in tools/)
CKDIR="$ROOT/checkpoints"
cd "$ROOT" || exit 1
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1

TFF="spread,obi,depth_imbalance,microprice,vol,ema,rsi,funding,oi,mark,trade_imb,trade_vol,trade_vwap"
TAUS="0,0.5,0.6,0.65,0.7,0.75,0.8,0.85"
CELLS="30000:10 60000:15 120000:25"   # horizon_ms:deadband_bp

for cell in $CELLS; do
  H="${cell%%:*}"; D="${cell##*:}"; HS=$((H/1000))
  echo "######### CELL ${HS}s / ${D}bp -- TRAIN #########"
  "$PY" tools/retrain.py --assets BTC,ETH,SOL --venues binance,mexc,hyperliquid \
    --dates 20260526,20260529 --horizon-ms "$H" --deadband-bp "$D" \
    --levels 20 --time-steps 300 --epochs 40 --early-stop 5 \
    --early-stop-metric cost_epnl --features "$TFF" --tag tfCE --ckpt-dir "$CKDIR"
  CK="$CKDIR/pool_btc+eth+sol_binance+mexc+hyperliquid_perp_${HS}s_${D}bp_l20_ts300_2d20260526-20260529_tfCE.ckpt"
  echo "######### CELL ${HS}s / ${D}bp -- SWEEP (day3 holdout) #########"
  "$PY" tools/tau_sweep.py --ckpt "$CK" --assets BTC,ETH,SOL \
    --venues binance,mexc,hyperliquid --date 20260530 --eval-full \
    --horizon-ms "$H" --deadband-bp "$D" --levels 20 --time-steps 300 \
    --features "$TFF" --fee-bp 4.4 --taus "$TAUS"
  echo "######### CELL ${HS}s / ${D}bp -- DONE #########"
done
echo "######### LABEL_GEOM_SWEEP_DONE #########"
