#!/usr/bin/env bash
# Seed-0 eval_fhe.py of the trained checkpoint (CKPT): stock ops and the P1 circuit (P1_CIRCUIT) in one load, then the
# P2 circuit (P2_CIRCUIT), then any CIRCUITS ("name=path ..."), all judged (alpha 1, no clamp). The cached-decoding
# check runs first: eval_fhe decodes with the cache, perplexity runs without it.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
python $G/results/full/scripts/cache_check.py "$CKPT" "$P2_CIRCUIT" 8 128 | tee "$R/cache_check.json"
python $G/eval_fhe.py --model "$CKPT" --seed 0 --mode both --fhe-config "$P1_CIRCUIT" --out "$R/eval_p1.json"
python $G/eval_fhe.py --model "$CKPT" --seed 0 --mode fhe --fhe-config "$P2_CIRCUIT" --out "$R/eval_p2.json"
for item in ${CIRCUITS:-}; do
  python $G/eval_fhe.py --model "$CKPT" --seed 0 --mode fhe --fhe-config "${item#*=}" --out "$R/eval_${item%%=*}.json"
done
