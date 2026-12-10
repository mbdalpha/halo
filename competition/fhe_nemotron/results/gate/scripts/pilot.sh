#!/usr/bin/env bash
# Gate pilot: calibrate one circuit from the prefix-5 profile, distil, then score FHE mode and the plaintext check.
# Env: COV (coverage), DECAY (poly_selective|static), EXACT (space-separated op families held exact), MINUTES, STEPS.
set -euo pipefail
R=$FHE_RUN_DIR
T=/mnt/fhe/runs/diag-v2-prefix5/activation_telemetry.json
python competition/fhe_nemotron/calibrate_ckks.py "$T" --out-dir "$R" --presets medium --coverage "${COV:-0.01}" \
  --norm-coverage "${NORM_COV:-0}"   --mamba-decay-mode "${DECAY:-poly_selective}" --suffix _init
python competition/fhe_nemotron/train_fhe_distill.py pilot --fhe-config "$R/fhe_circuit_config_medium_init.json" \
  --out "$R" --steps "${STEPS:-450}" --minutes "${MINUTES:-75}" ${EXACT:+--exact-ops $EXACT}
EXACT_EVAL=""
if [ -n "${EXACT:-}" ]; then EXACT_EVAL="--exact-ops pilot=$(echo $EXACT | tr ' ' ',')"; fi
python competition/fhe_nemotron/gate_eval.py --out "$R/report.json" --student "$R/checkpoint" --plaintext \
  --circuit "pilot=$R/checkpoint/fhe_circuit_config.json" $EXACT_EVAL --score-from 5 --ppl-windows 32
