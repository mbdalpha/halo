#!/usr/bin/env bash
# Base model under the Halo-native P3 circuit, seeds 0, 1 and 2, in the stock Halo 1.3.1 image on HF Jobs (1x H200).
# Same eval_fhe.py settings as full_eval.sh's halo_s{0,1,2}_p3 runs (judged, alpha 1, no clamp, batch 64), so each seed
# draws the same GSM8K/ARC/IFEval items and WikiText windows and the two arms pair item for item.
#   JOB_ENV= EXTRA_PATHS=competition/fhe_nemotron/eval_data_prereg ARTIFACTS=<bucket path> \
#     bash competition/fhe_nemotron/results/halo_native/scripts/hf_job.sh base_p3_eval.sh h200 50m
# Reports land in $OUT/eval/base_s<seed>_p3.json and are copied to /artifacts after each seed.
set -euo pipefail
OUT=${OUT:-/tmp/base_p3}
ART=/artifacts
G=competition/fhe_nemotron
export FHE_FUSED_CHEBYSHEV=1
BASE=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
BASE_REV=dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f
CIRCUIT_REPO=mbdalpha/nemotron-3-nano-4b-fhe
CIRCUIT_REV=261af3bcdc864ccadc7076594977da6d3dc779a9
CIRCUIT_SHA=381d9933b833be1f53038738626ca976414b4e758287164e666317ff66ba8c13
mkdir -p "$OUT/eval" "$ART"
exec > >(tee -a "$OUT/job.log") 2>&1
finish() {
  local rc=$?
  cp -rf "$OUT"/. "$ART"/ 2>/dev/null || true
  exit "$rc"
}
trap finish EXIT
stamp() { echo "== $(date -u +%FT%TZ) $*"; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CIRCUIT=$(python -c "import sys; from huggingface_hub import hf_hub_download as d; \
print(d(sys.argv[1], 'circuits/p3.json', revision=sys.argv[2]))" "$CIRCUIT_REPO" "$CIRCUIT_REV")
echo "$CIRCUIT_SHA  $CIRCUIT" | sha256sum -c -
for seed in 0 1 2; do
  stamp "base P3 seed $seed"
  python $G/eval_fhe.py --model "$BASE" --revision "$BASE_REV" --seed "$seed" --mode fhe --fhe-config "$CIRCUIT" \
    --out "$OUT/eval/base_s${seed}_p3.json"
  cp -rf "$OUT"/. "$ART"/ 2>/dev/null || true
done
stamp "done"
