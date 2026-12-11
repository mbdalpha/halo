#!/usr/bin/env bash
# Zero-shot static-norm family sweep: 028bf61e under the P3 circuit with one norm family at a time made static
# (degree 0, c = median(v)^-1/2, folded into the next projection), calibrated downstream of itself on 128 corpus calib
# rows and scored at alpha 1 with no clamp: WikiText-103 test ppl (64 windows), KL to the same weights' stock ops on
# 24 held-out chat rows. The prefix:1 pair keeps only the first token in plaintext (positions 1-4 run through the
# static norms) to show what the 5-token plaintext prefix does for static norms.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
python $G/seq_calibrate.py diag --model "$LOCKED_MODEL" --revision "$LOCKED_REV" --corpus "$CORPUS" \
  --out "$R/report.json" --save-configs --ppl-windows 64 --kl-rows 8 \
  --variant "p3=$P3" \
  --variant "s_attn=$P3,static:attention" \
  --variant "s_mlp=$P3,static:mlp" \
  --variant "s_mamba=$P3,static:mamba" \
  --variant "s_pre=$P3,static:attention+mlp+mamba" \
  --variant "s_group=$P3,static:group" \
  --variant "s_pre_group=$P3,static:attention+mlp+mamba+group" \
  --variant "p3_prefix1=$P3,prefix:1" \
  --variant "s_pre_prefix1=$P3,static:attention+mlp+mamba,prefix:1" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-300 "$R/ckks_budget.jsonl"
