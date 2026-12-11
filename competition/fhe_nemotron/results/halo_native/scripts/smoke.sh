#!/usr/bin/env bash
# Smoke of halo_fhe_distill.py inside the stock Halo 1.3.1 image, from a checkout at the working directory: the CPU
# tests, 10 steps of the production recipe (three recalibrations, the final save) and a check of that checkpoint, then
# 3 steps with alpha ramping 0 -> 1 over the run. Outputs go to $OUT (default /tmp/halo-fhe-smoke).
set -euo pipefail
OUT=${OUT:-/tmp/halo-fhe-smoke}
RECIPE=competition/fhe_nemotron/configs/halo_fhe_nemotron4b.yaml
S=competition/fhe_nemotron/results/halo_native/scripts
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
grep -m1 '^version' /workspace/pyproject.toml || true
python -c "import json, halo, torch, transformers; print(json.dumps({'halo_path': halo.__file__, 'torch': torch.__version__, 'transformers': transformers.__version__}))"
python -m pytest -q -p no:cacheprovider competition/fhe_nemotron/tests/test_halo_fhe_distill.py

python -m competition.fhe_nemotron.halo_fhe_distill "$RECIPE" --max_steps=10 --output_dir="$OUT/recipe"
echo "== fhe_steps.jsonl (recipe)"; cat "$OUT/recipe/fhe_steps.jsonl"
echo "== log_history (recipe)"; python -c "import json, sys; [print(json.dumps(r)) for r in json.load(open(sys.argv[1]))['log_history']]" \
  "$OUT/recipe/checkpoint-10/trainer_state.json"
ls -la "$OUT/recipe/checkpoint-10"
python "$S/verify_checkpoint.py" "$OUT/recipe/checkpoint-10" --out "$OUT/verify.json"

python -m competition.fhe_nemotron.halo_fhe_distill "$RECIPE" --max_steps=3 --fhe_homotopy_frac=1.0 \
  --save_strategy=no --output_dir="$OUT/ramp"
echo "== fhe_steps.jsonl (ramp)"; cat "$OUT/ramp/fhe_steps.jsonl"
