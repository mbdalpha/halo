#!/usr/bin/env bash
# TaperNorm-style post-training of 028bf61e toward static $TARGET norms (+-joined schema.NORM_SITES). The training
# circuit is P1 (soft norms with a Newton step, static Mamba decay; activations and attention exact) with the $TARGET
# norms static. Alpha ramps 0 -> 1 on the $TARGET norms only over the first $TAPER_FRAC of the steps; every other
# op holds alpha 1 from step 0. L_rms pulls each $TARGET norm's token rms toward its 1/c. Forward KL to the base
# model (dfaf35de) on every position, half the micro-batches on stock ops (the anchor). Rows past the 32,000 the full
# run trained on, in the same seed-0 order (SKIP_ROWS). The circuit refits on the student at 25/50/75%. INIT starts
# from another checkpoint; KEEP_SOFT (+-joined layers) keeps those layers' $TARGET norms soft.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
TARGET=${TARGET:-mlp}
python $G/train_fhe_distill.py pilot --init "${INIT:-$LOCKED_CKPT}" --out "$R" --corpus "$CORPUS" \
  --calibrate "$P1_NORMS,static:$TARGET${KEEP_SOFT:+,keep_soft:$KEEP_SOFT},exact:attn+mlp+mamba_silu" --calib-rows 64 \
  --taper-norms "$TARGET" --homotopy-frac "${TAPER_FRAC:-0.4}" --rms-weight "${RMS_WEIGHT:-0.1}" \
  --grad-accum 16 --max-length 1024 --lr "${LR:-1.5e-5}" --anchor-every 2 --var-weight 0.2 \
  --recalibrate-at 0.25 0.5 0.75 --max-auto-recalibrations 8 --skip-rows "${SKIP_ROWS:-32000}" \
  --steps "${STEPS:-400}" --minutes "${MINUTES:-45}" --save-every "${SAVE_EVERY:-200}"
