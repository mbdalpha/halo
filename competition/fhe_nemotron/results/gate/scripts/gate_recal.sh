#!/usr/bin/env bash
# Gate eval of a pilot checkpoint (CKPT) under a circuit recalibrated after training (CIRCUIT, from diag8.sh), next to
# the same design calibrated on the base weights (Base-FHE) and the stock base model, plus the circuit's CKKS levels.
# Env: CKPT, CIRCUIT, SPEC (the CalibrationSpec CIRCUIT was calibrated with).
set -euo pipefail
R=$FHE_RUN_DIR
G=competition/fhe_nemotron
python $G/results/gate/scripts/ckks_budget.py "$CIRCUIT" > "$R/ckks_budget.json"
cat "$R/ckks_budget.json"
python $G/seq_calibrate.py diag --out "$R/base_calibration.json" --save-configs --ppl-windows 32 --variant "base=$SPEC"
python $G/gate_eval.py --out "$R/report_base.json" --base --circuit "recal=$R/fhe_circuit_config_base.json" \
  --score-from 5 --ppl-windows 32 --gsm8k-n 64 --gsm8k-n-plaintext 256
python $G/gate_eval.py --out "$R/report.json" --student "$CKPT" --plaintext --circuit "recal=$CIRCUIT" \
  --score-from 5 --ppl-windows 32 --gsm8k-n 64 --gsm8k-n-plaintext 256
