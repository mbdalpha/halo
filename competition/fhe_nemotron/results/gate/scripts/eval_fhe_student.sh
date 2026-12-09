#!/usr/bin/env bash
# eval_fhe.py (WS4) on a pilot checkpoint, both modes, seed 0, after stamping its held-exact op families into the
# checkpoint's circuit config. Env: CKPT (checkpoint dir), EXACT (comma-separated op families).
set -euo pipefail
G=competition/fhe_nemotron/results/gate
python $G/scripts/with_exact_ops.py "$CKPT/fhe_circuit_config.json" "$CKPT/fhe_circuit_config.json" "$EXACT"
python competition/fhe_nemotron/eval_fhe.py --model "$CKPT" --seed 0 --mode both --preset medium \
  --out "$FHE_RUN_DIR/eval_report.json"
