#!/usr/bin/env bash
# The screen's winner as a checkpoint, calibrated on itself. With T or X, writes the combination
# trained + S * (X - trained) + T * (base - trained) (recovery.py soup; trained = TRAINED, the screen's --trained,
# default the full run's final checkpoint) to $FHE_RUN_DIR/checkpoint; otherwise uses CKPT.
# Then results/full/scripts/recal.sh's calibration (128 corpus calib
# rows, 32 WikiText-103 windows, KL to its own stock ops) of the five circuits the 028bf61e repo ships, and their CKKS
# budgets. 128 calibration rows need an H200.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
A=act:lsq,relu2_margin:3
if [ -n "${T:-}${X:-}" ]; then
  XS=()
  [ -n "${X:-}" ] && XS=(--x "$X" --s "${S:-1}")
  python $G/results/final/recovery/scripts/recovery.py soup --trained "${TRAINED:-/mnt/fhe/runs/full-p1/checkpoint}" \
    --t "${T:-0}" "${XS[@]}" --out "$R/checkpoint"
  CKPT=$R/checkpoint
fi
python $G/seq_calibrate.py diag --model "$CKPT" --revision "" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p1=$P1" \
  --variant "p2=$P1_NORMS,$A,relu2_deg:127,silu_deg:127,exact:attn" \
  --variant "p15=$P1_NORMS,$A,relu2_deg:127,exact:attn+mamba_silu" \
  --variant "p2n0=$NORMS,norm_deg:15,norm_newton:0,$A,relu2_deg:127,silu_deg:127,exact:attn" \
  --variant "p1n0=$NORMS,norm_deg:15,norm_newton:0,exact:attn+mlp+mamba_silu"
# seq_calibrate records a failed variant in its report and exits 0.
ls "$R"/fhe_circuit_config_p1.json "$R"/fhe_circuit_config_p2.json
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cat "$R/ckks_budget.jsonl"
