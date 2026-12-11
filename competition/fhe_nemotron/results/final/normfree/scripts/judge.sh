#!/usr/bin/env bash
# Judged eval on a pinned H100, the hardware of results/final/ablation_p3_exact_ops (whose p3_all and stock arms
# are 028bf61e's references): eval_fhe's seed-0 GSM8K (200), ARC-Challenge (250) and WikiText-103 (64 windows).
#   candidate_static: $CKPT under $STATIC_CFG (arm p3_all) and stock ops (arm stock)
#   locked_static:    028bf61e under $LOCKED_CFG, a static circuit calibrated on 028bf61e (optional)
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
python $G/results/final/scripts/p3_exact_ops.py --model "$CKPT" --revision "" --arms p3_all,stock \
  --fhe-config "$STATIC_CFG" --out "$R/candidate_static" --budget-min 60
if [ -n "${LOCKED_CFG:-}" ]; then
  python $G/results/final/scripts/p3_exact_ops.py --model "$LOCKED_MODEL" --revision "$LOCKED_REV" --arms p3_all \
    --fhe-config "$LOCKED_CFG" --out "$R/locked_static" --budget-min 60
fi
