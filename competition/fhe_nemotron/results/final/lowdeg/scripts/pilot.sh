#!/usr/bin/env bash
# Lever 3 step 2: warm-start distillation that pulls every SiLU input below SILU_TARGET (L_range) while the circuit
# runs as judged (alpha 1, no clamp) from step 0, half the micro-batches anchored to stock ops, teacher the base model.
# The circuit is P2's design (P1 norms, attention exact, ReLU^2 degree RELU2_DEG) with degree-31 SiLU, except that a
# SiLU whose largest input exceeds SILU_WIDE_ABOVE keeps degree SILU_WIDE_DEG. It is calibrated on the student first and
# recalibrated at 25/50/75% of the run, so a site the penalty has pulled under the threshold drops to degree 31 there
# (a homotopy in degree rather than in alpha: the circuit stays as good as P2 throughout). Train unequalized weights and
# equalize ReLU^2 afterwards: equalized up_proj rows are up to 128x smaller, so Adam's steps are up to 128x larger
# relative to them, and a run from the equalized checkpoint diverged (KL and stock-ops KL rising from step 10).
# Env: INIT (checkpoint dir), STEPS, MINUTES, RELU2_DEG, RELU2_MARGIN, SILU_TARGET, SILU_WIDE_DEG, SILU_WIDE_ABOVE,
# RANGE_WEIGHT, LR. Rows: the corpus's seed-0 order past the 32,000 the full run trained on.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
SPEC=$P1_NORMS,act:lsq,relu2_deg:${RELU2_DEG:-127},relu2_margin:${RELU2_MARGIN:-3},silu_deg:31,silu_margin:0.25
SPEC=$SPEC,silu_target:${SILU_TARGET:-12},silu_wide_deg:${SILU_WIDE_DEG:-127},silu_wide_above:${SILU_WIDE_ABOVE:-20}
SPEC=$SPEC,exact:attn
python $G/train_fhe_distill.py pilot --init "$INIT" --corpus "$CORPUS" --calibrate "$SPEC" --calib-rows 64 \
  --grad-accum 16 --max-length 1024 --lr "${LR:-1.5e-5}" --anchor-every 2 --homotopy-frac 0 --var-weight 0.2 \
  --range-weight "${RANGE_WEIGHT:-300}" --recalibrate-at 0.25 0.5 0.75 --max-auto-recalibrations 8 \
  --skip-rows 32000 --steps "${STEPS:-400}" --minutes "${MINUTES:-60}" --log-every 5 --out "$R"
python $G/results/gate/scripts/ckks_budget.py "$R/checkpoint/fhe_circuit_config.json" > "$R/ckks_budget.json"
cut -c1-300 "$R/ckks_budget.json"
