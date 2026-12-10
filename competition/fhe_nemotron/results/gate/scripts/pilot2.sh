#!/usr/bin/env bash
# Gate pilot v2: calibrate the circuit on the student downstream of itself (seq_calibrate), distil it exactly as it is
# judged (no clamps) with a plaintext anchor, then score judging mode (alpha=1, no clamp) next to the stock base model
# and the student with stock ops (the plaintext check), and count the circuit's CKKS levels.
# Env: SPEC (a CalibrationSpec), STEPS, MINUTES, ANCHOR (every k-th micro-batch runs stock ops), LR, EXTRA (more
# train_fhe_distill.py flags).
set -euo pipefail
R=$FHE_RUN_DIR
G=competition/fhe_nemotron
python $G/train_fhe_distill.py pilot --calibrate "$SPEC" --out "$R" --steps "${STEPS:-300}" \
  --minutes "${MINUTES:-45}" --anchor-every "${ANCHOR:-4}" --lr "${LR:-3e-5}" ${EXTRA:-}
python $G/results/gate/scripts/ckks_budget.py "$R/checkpoint/fhe_circuit_config.json" > "$R/ckks_budget.json"
cat "$R/ckks_budget.json"
python $G/gate_eval.py --out "$R/report.json" --base --student "$R/checkpoint" --plaintext \
  --circuit "pilot=$R/checkpoint/fhe_circuit_config.json" --score-from 5 --ppl-windows 32 \
  --gsm8k-n 64 --gsm8k-n-plaintext 256
