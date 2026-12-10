#!/usr/bin/env bash
# P3 step 3: gate eval of a full-polynomial circuit (P3, attention included) next to P2 (attention exact) and the same
# weights' stock ops, in judged mode (alpha 1, no clamp): WikiText-103 test ppl (32 windows), ARC-Challenge (first
# 200), GSM8K (first 64, circuits decoded without a cache), plus each circuit's CKKS levels and refreshes.
# Env: P3 and P2 (circuit configs); P3B (optional) a second P3 circuit scored without GSM8K; STUDENT (optional) a
# trained checkpoint instead of 028bf61e.
set -euo pipefail
export FHE_FUSED_CHEBYSHEV=1
R=$FHE_RUN_DIR
G=competition/fhe_nemotron
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
python $G/results/gate/scripts/ckks_budget.py "$P3" "$P2" ${P3B:+"$P3B"} > "$R/ckks_budget.jsonl"
cut -c1-400 "$R/ckks_budget.jsonl"
python $G/gate_eval.py --model "$MODEL" --revision "$REV" ${STUDENT:+--student "$STUDENT"} --plaintext \
  --circuit "p3=$P3" --circuit "p2=$P2" ${P3B:+--circuit "p3b=$P3B"} --no-gsm8k-for p3b --score-from 5 --ppl-windows 32 --arc-n 200 --gsm8k-n 64 \
  --out "$R/report.json"
