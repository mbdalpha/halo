#!/usr/bin/env bash
# eval_fhe.py of one model (MODEL, optional REVISION) over SEEDS, judged circuits (alpha 1, no clamp) from CIRCUITS
# ("name=path ..."). With STOCK=1 the first circuit runs as --mode both, so stock ops share its model load.
# Reports land in $FHE_RUN_DIR/<TAG>_s<seed>_<name>.json.
set -euo pipefail
export FHE_FUSED_CHEBYSHEV=1
G=competition/fhe_nemotron
REV=()
[ -n "${REVISION:-}" ] && REV=(--revision "$REVISION")
for seed in $SEEDS; do
  first=1
  for item in $CIRCUITS; do
    mode=fhe
    [ "$first" = 1 ] && [ "${STOCK:-0}" = 1 ] && mode=both
    first=0
    python $G/eval_fhe.py --model "$MODEL" "${REV[@]}" --seed "$seed" --mode "$mode" --fhe-config "${item#*=}" \
      --out "$FHE_RUN_DIR/${TAG}_s${seed}_${item%%=*}.json"
  done
done
