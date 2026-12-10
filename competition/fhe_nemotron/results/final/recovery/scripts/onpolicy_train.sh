#!/usr/bin/env bash
# On-policy IFEval recovery: STEPS (200) steps from 028bf61e (the full run's final checkpoint) on the base model's own
# greedy answers (rollouts.py: instruction_following prompts plus math/STEM/knowledge replay prompts), base teacher,
# stock ops on 3 of every 4 micro-batches and the judged P1 circuit on the 4th, lr 8e-6 cosine. Then
# recovery.py screen --heldout of the result and of its 15% soup toward base, with base and 028bf61e as stock IFEval
# references on the union and the held-out items. Env: ROWS, STEPS, LR, MINUTES.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
FULL=/mnt/fhe/runs/full-p1/checkpoint
python $G/train_fhe_distill.py pilot --init $FULL --corpus "$CORPUS" \
  --rows-jsonl "${ROWS:-/mnt/fhe/runs/onpolicy-ifeval/base_rollouts.jsonl}" \
  --calibrate "$P1" --calib-rows 64 --grad-accum 16 --max-length 1024 --lr "${LR:-8e-6}" --circuit-every 4 \
  --homotopy-frac 0 --var-weight 0.2 --max-auto-recalibrations 8 --steps "${STEPS:-200}" \
  --minutes "${MINUTES:-35}" --out "$R"
export FHE_FUSED_CHEBYSHEV=1
python $G/results/final/recovery/scripts/recovery.py screen --heldout --trained "$R/checkpoint" --out "$R/screen" \
  --p1 "$P1" --corpus "$CORPUS" --p1-ifeval-min 0 soup:0 soup:0.15 ref:soup:1 ref:ckpt:$FULL
