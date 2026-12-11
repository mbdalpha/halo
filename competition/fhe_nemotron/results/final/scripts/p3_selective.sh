#!/usr/bin/env bash
# P3-Selective seed-0 probe: P3's calibration recipe (diag_staged.sh's st2) with poly_selective Mamba decay
# (degree 7, per-head u domain = observed range widened by 25% of its width at each end) on 028bf61e, calibrated
# downstream of itself on the same 128 corpus rows; P3 itself recalibrated beside it as a control. Then the selective
# circuit scored judged (alpha 1, no clamp, unclamped signed-log prefill scan) on p3_exact_ops.py's seed-0 items.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
P3=$P1_NORMS,act:lsq,relu2_margin:3,relu2_deg:127,silu_deg:127
P3=$P3,attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2
SEL=decay:poly_selective,decay_deg:7,decay_margin:0.25
python $G/seq_calibrate.py diag --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$R/calib/report.json" \
  --save-configs --ppl-windows 32 --variant "p3sel=$P3,$SEL" ${CONTROL:+--variant "p3=$P3"}
for c in "$R"/calib/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-400 "$R/ckks_budget.jsonl"
python $G/results/final/scripts/p3_selective_eval.py --model "$MODEL" --revision "$REV" \
  --fhe-config "$R/calib/fhe_circuit_config_p3sel.json" --out "$R/eval"
