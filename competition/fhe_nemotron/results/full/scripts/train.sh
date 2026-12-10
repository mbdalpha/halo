#!/usr/bin/env bash
# Full P1 post-training on WS3's corpus: the circuit calibrated downstream of itself on the corpus's calib split,
# distilled as judged with the plaintext anchor, recalibrated at 25/50/75% of the run, a checkpoint every 500 steps.
# Env: STEPS, MINUTES (the time budget stops the loop early and still saves).
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
python $G/train_fhe_distill.py pilot $TRAIN_FLAGS --out "$R" --steps "${STEPS:-2000}" --minutes "${MINUTES:-220}" \
  --save-every 500
python $G/results/gate/scripts/ckks_budget.py "$R/checkpoint/fhe_circuit_config.json" > "$R/ckks_budget.json"
cat "$R/ckks_budget.json"
