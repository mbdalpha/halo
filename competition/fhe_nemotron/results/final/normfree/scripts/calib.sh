#!/usr/bin/env bash
# Calibrate the P3 circuit with static $TARGET norms, and plain P3, on the trained candidate $CKPT (128 corpus calib
# rows need an H200), scoring each as sweep.sh does. judge.sh then scores the saved circuits on an H100.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
python $G/seq_calibrate.py diag --model "$CKPT" --revision "" --corpus "$CORPUS" --out "$R/calib/report.json" \
  --save-configs --ppl-windows 64 --kl-rows 8 \
  --variant "p3=$P3" --variant "static=$P3,static:$TARGET"
python $G/results/gate/scripts/ckks_budget.py "$R"/calib/fhe_circuit_config_*.json > "$R/calib/ckks_budget.jsonl"
