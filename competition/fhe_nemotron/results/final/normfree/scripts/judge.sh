#!/usr/bin/env bash
# Judged eval on a pinned H100, the hardware of results/final/ablation_p3_exact_ops (whose p3_all and stock arms
# are 028bf61e's references): eval_fhe's seed-0 GSM8K (200), ARC-Challenge (250) and WikiText-103 (64 windows).
#   candidate_$TAG: $CKPT under $STATIC_CFG (arm p3_all) and, unless NO_STOCK is set, stock ops (arm stock)
#   locked_$TAG:    028bf61e under $LOCKED_CFG, a static circuit calibrated on 028bf61e (optional)
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
TAG=${TAG:-static}
ARMS=p3_all
[ -n "${NO_STOCK:-}" ] || ARMS=p3_all,stock
python $G/results/final/scripts/p3_exact_ops.py --model "$CKPT" --revision "" --arms "$ARMS" \
  --fhe-config "$STATIC_CFG" --out "$R/candidate_$TAG" --budget-min 60
if [ -n "${LOCKED_CFG:-}" ]; then
  python $G/results/final/scripts/p3_exact_ops.py --model "$LOCKED_MODEL" --revision "$LOCKED_REV" --arms p3_all \
    --fhe-config "$LOCKED_CFG" --out "$R/locked_$TAG" --budget-min 60
fi
