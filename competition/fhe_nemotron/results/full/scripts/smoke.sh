#!/usr/bin/env bash
# Every stage of the full run at toy size, on the real model and corpus: 4 training steps (three recalibrations, one
# mid-run checkpoint), a two-variant recalibration diag, eval_fhe.py on 2 items per task under the P2 circuit, and the
# cached-vs-uncached decoding check. Deletes its checkpoints at the end.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
python -m pytest -q $G/tests -p no:cacheprovider -W ignore::DeprecationWarning
python $G/train_fhe_distill.py pilot $TRAIN_FLAGS --out "$R" --steps 4 --minutes 20 --save-every 2
ls "$R" "$R/checkpoint"
export FHE_FUSED_CHEBYSHEV=1
python $G/seq_calibrate.py diag --model "$R/checkpoint" --revision "" --corpus "$CORPUS" --out "$R/diag.json" \
  --save-configs --ppl-windows 2 --kl-rows 1 \
  --variant "p1=$P1" \
  --variant "p2=$P1_NORMS,act:lsq,relu2_deg:127,relu2_margin:3,silu_deg:127,exact:attn"
python $G/eval_fhe.py --model "$R/checkpoint" --seed 0 --mode both --fhe-config "$R/fhe_circuit_config_p2.json" \
  --limit 2 --out "$R/eval_smoke.json"
python $G/results/full/scripts/cache_check.py "$R/checkpoint" "$R/fhe_circuit_config_p2.json" 4 64
rm -rf "$R"/checkpoint "$R"/checkpoint-step*
