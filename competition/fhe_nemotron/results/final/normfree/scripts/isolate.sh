#!/usr/bin/env bash
# Follow-up to sweep.sh, where every static pre-norm family failed under P3. Is that the static norm itself or the
# polynomial ops after it? iso_*: the static family with the other norms soft and every other op exact (attention,
# ReLU^2, SiLU, group norms, decay), so only the static scale and the soft norms are approximate. p1_*: the static
# family in the P1 training circuit (soft norms + group norms, static decay; activations and attention exact). Same
# calibration and scoring as sweep.sh.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
ISO="$P1_NORMS,exact:attn+mlp+mamba_silu+mamba_norm+mamba_decay"
P1="$P1_NORMS,exact:attn+mlp+mamba_silu"
python $G/seq_calibrate.py diag --model "$LOCKED_MODEL" --revision "$LOCKED_REV" --corpus "$CORPUS" \
  --out "$R/report.json" --ppl-windows 64 --kl-rows 8 \
  --variant "iso_ref=$ISO" \
  --variant "iso_attn=$ISO,static:attention" \
  --variant "iso_mlp=$ISO,static:mlp" \
  --variant "iso_mamba=$ISO,static:mamba" \
  --variant "iso_pre=$ISO,static:attention+mlp+mamba" \
  --variant "p1_ref=$P1" \
  --variant "p1_mlp=$P1,static:mlp" \
  --variant "p1_group=$P1,static:group" \
  --variant "p1_mlp_group=$P1,static:mlp+group"
