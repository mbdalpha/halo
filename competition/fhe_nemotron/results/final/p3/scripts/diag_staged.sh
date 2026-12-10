#!/usr/bin/env bash
# P3 step 1b: the exp design with its division moved between the squarings (attn_norm:staged). diag.sh showed one final
# 1/Z cannot work: the row max sits up to 35 logits above the first key, so Z spans ~11 decades. Staged divides after
# each of the 5 squarings by a relative-fit degree-31 1/z (2 or 3 Newton steps; degree 15 lets z p(z) leave (0, 2)
# inside its domain, so Newton diverges) of the sum of squares of a
# near-distribution, which stays inside [1/n, 1]. Same calibration and scoring as diag.sh.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
P2=$P1_NORMS,act:lsq,relu2_margin:3,relu2_deg:127,silu_deg:127
ST=attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31
ONLY_ATTN=exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay
python $G/seq_calibrate.py diag --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p2=$P2,exact:attn" \
  --variant "st2=$P2,$ST,attn_newton:2" \
  --variant "st3=$P2,$ST,attn_newton:3" \
  --variant "st2_only=$ST,attn_newton:2,$ONLY_ATTN" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-400 "$R/ckks_budget.jsonl"
