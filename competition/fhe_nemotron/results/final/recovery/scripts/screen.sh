#!/usr/bin/env bash
# Zero-training IFEval-recovery screen (recovery.py screen) around the full run's final checkpoint: weight soups toward
# the base model and the run's step-500/1000/1500 checkpoints, each with its own P1 circuit (results/full recipe, 128
# corpus calib rows; an H100 runs out of memory calibrating 128 rows). CANDIDATES overrides the list.
set -euo pipefail
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
CK=/mnt/fhe/runs/full-p1
python $G/results/final/recovery/scripts/recovery.py screen --trained $CK/checkpoint --out "$FHE_RUN_DIR" \
  --p1 "$P1" --corpus "$CORPUS" ${CANDIDATES:-light:soup:0 soup:0.2 soup:0.1 soup:0.25 soup:0.15 \
  ckpt:$CK/checkpoint-step1500 ckpt:$CK/checkpoint-step1000 ckpt:$CK/checkpoint-step500}
