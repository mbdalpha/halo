#!/usr/bin/env bash
# P3 step 1: zero-shot full-polynomial circuits on 028bf61e. P2's recipe for every other op (soft norms, degree-127
# ReLU^2 and SiLU) with the four softmaxes replaced by sq_poly attention, never negative by construction:
#   A  (u + b)^2          affine kernel, b per head by total variation to the softmax
#   B  relu(u + b)^2      g ~ relu (degree 31, least squares), squared
#   C  exp(u)             g ~ exp(u/2) squared once (degree 15 / 31), or g ~ exp(u/32) squared 5 times (degree 7)
# u is each score less the row's first-key score (cs: a static per-head shift instead). Rows divide by a count-scaled
# soft 1/z (degree 15, 2 Newton steps). Calibrated downstream of itself on 128 corpus calib rows (H200), scored at
# alpha 1 with no clamp: WikiText-103 test ppl (32 windows), KL to the checkpoint's stock ops on held-out chats.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
P2=$P1_NORMS,act:lsq,relu2_margin:3,relu2_deg:127,silu_deg:127
SQ=attn:sq_poly,attn_norm:count_inv,attn_inv_deg:15,attn_newton:2
ONLY_ATTN=exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay
python $G/seq_calibrate.py diag --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p2=$P2,exact:attn" \
  --variant "a=$P2,$SQ,attn_kernel:affine" \
  --variant "b31=$P2,$SQ,attn_kernel:relu,attn_deg:31" \
  --variant "c15=$P2,$SQ,attn_kernel:exp,attn_deg:15" \
  --variant "c31=$P2,$SQ,attn_kernel:exp,attn_deg:31" \
  --variant "c7s5=$P2,$SQ,attn_kernel:exp,attn_deg:7,attn_sq:5" \
  --variant "c7s5_static=$P2,$SQ,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_shift:static" \
  --variant "c7s5_only=$SQ,attn_kernel:exp,attn_deg:7,attn_sq:5,$ONLY_ATTN" \
  ${EXTRA_VARIANTS:-}
# seq_calibrate records a failed variant in its report and exits 0.
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-400 "$R/ckks_budget.jsonl"
