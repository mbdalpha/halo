#!/usr/bin/env bash
# Judged eval of a norm-free candidate: calibrate the P3 circuit with static $TARGET norms (and plain P3) on $CKPT,
# then score eval_fhe's seed-0 GSM8K (200), ARC-Challenge (250) and WikiText-103 (64 windows) under the static circuit
# and under stock ops (p3_exact_ops.py arms p3_all and stock), the same items as results/final/ablation_p3_exact_ops.
# LOCKED_CFG (optional): a static circuit calibrated on 028bf61e, also scored on 028bf61e (arm p3_all).
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
TARGET=${TARGET:-mlp}
python $G/seq_calibrate.py diag --model "$CKPT" --revision "" --corpus "$CORPUS" --out "$R/diag/report.json" \
  --save-configs --ppl-windows 64 --kl-rows 8 \
  --variant "p3=$P3" --variant "static=$P3,static:$TARGET"
python $G/results/gate/scripts/ckks_budget.py "$R"/diag/fhe_circuit_config_*.json > "$R/ckks_budget.jsonl"
python $G/results/final/scripts/p3_exact_ops.py --model "$CKPT" --revision "" --arms p3_all,stock \
  --fhe-config "$R/diag/fhe_circuit_config_static.json" --out "$R/candidate_static" --budget-min 60
if [ -n "${P3_ARM:-}" ]; then
  python $G/results/final/scripts/p3_exact_ops.py --model "$CKPT" --revision "" --arms p3_all \
    --fhe-config "$R/diag/fhe_circuit_config_p3.json" --out "$R/candidate_p3" --budget-min 60
fi
if [ -n "${LOCKED_CFG:-}" ]; then
  python $G/results/final/scripts/p3_exact_ops.py --model "$LOCKED_MODEL" --revision "$LOCKED_REV" --arms p3_all \
    --fhe-config "$LOCKED_CFG" --out "$R/locked_static" --budget-min 60
fi
