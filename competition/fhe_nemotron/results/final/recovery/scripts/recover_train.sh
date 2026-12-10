#!/usr/bin/env bash
# Short IFEval-recovery run from the full run's final checkpoint (028bf61e on the volume): the base model as teacher,
# instruction_following rows of the corpus the full run never saw (past its 32,000 rows of the seed-0 order), stock ops
# on 3 of every 4 micro-batches (75% plaintext anchor) and the judged P1 circuit on the 4th, lr 1e-5 cosine. Then the
# screen's measurements of the result (recovery.py screen, soup:0 = the checkpoint itself) and, when its stock IFEval
# union reaches MIN_IFEVAL, prep.sh's five-circuit calibration of it. Env: STEPS, LR, MINUTES, MIN_IFEVAL; to continue
# an earlier run, INIT (its checkpoint), SKIP_ROWS (past its rows), SAVE_EVERY, CANDIDATES (screen list) and PREP=0.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
python $G/train_fhe_distill.py pilot --init "${INIT:-/mnt/fhe/runs/full-p1/checkpoint}" --corpus "$CORPUS" \
  --skip-rows "${SKIP_ROWS:-32000}" --save-every "${SAVE_EVERY:-0}" \
  --domains instruction_following --calibrate "$P1" --calib-rows 64 --grad-accum 16 --max-length 1024 \
  --lr "${LR:-1e-5}" --circuit-every 4 --homotopy-frac 0 --var-weight 0.2 --max-auto-recalibrations 8 \
  --steps "${STEPS:-200}" --minutes "${MINUTES:-20}" --out "$R"
export FHE_FUSED_CHEBYSHEV=1
python $G/results/final/recovery/scripts/recovery.py screen --trained "$R/checkpoint" --out "$R/screen" --p1 "$P1" \
  --corpus "$CORPUS" ${CANDIDATES:-soup:0}
[ "${PREP:-1}" = 0 ] && exit 0
acc=$(python -c "import json; print(json.load(open('$R/screen/soup0.json'))['stock']['ifeval']['acc'])")
echo "stock IFEval union: $acc (prep threshold ${MIN_IFEVAL:-83.5})"
if python -c "import sys; sys.exit(0 if $acc >= ${MIN_IFEVAL:-83.5} else 1)"; then
  mkdir -p "$R/prep"
  FHE_RUN_DIR=$R/prep CKPT=$R/checkpoint bash $G/results/final/recovery/scripts/prep.sh
fi
