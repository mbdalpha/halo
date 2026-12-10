#!/usr/bin/env bash
# Lever 3 step 1: per-neuron power-of-two equalization of every ReLU^2 (equalize_relu2.py: bit-identical stock logits),
# saved to $FHE_RUN_DIR/checkpoint, then ReLU^2 at degree 31/15 recalibrated on it at several margins with SiLU kept at
# degree 127, and P2 itself for reference. Same judged scoring as zeroshot.sh.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
CKPT=$R/checkpoint
python $G/results/final/lowdeg/scripts/equalize_relu2.py --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$CKPT"
A=$P1_NORMS,act:lsq,silu_deg:127,exact:attn
python $G/seq_calibrate.py diag --model "$CKPT" --revision "" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p2=$A,relu2_deg:127,relu2_margin:3" \
  --variant "r31m025=$A,relu2_deg:31,relu2_margin:0.25" \
  --variant "r31m05=$A,relu2_deg:31,relu2_margin:0.5" \
  --variant "r31m1=$A,relu2_deg:31,relu2_margin:1" \
  --variant "r15m025=$A,relu2_deg:15,relu2_margin:0.25" \
  --variant "r15m05=$A,relu2_deg:15,relu2_margin:0.5" \
  --variant "r15m1=$A,relu2_deg:15,relu2_margin:1" \
  --variant "s31w127=$A,relu2_deg:127,relu2_margin:3,silu_deg:31,silu_wide_deg:127,silu_wide_above:20" \
  --variant "s31w63=$A,relu2_deg:127,relu2_margin:3,silu_deg:31,silu_wide_deg:63,silu_wide_above:20" \
  --variant "a31w63=$A,relu2_deg:31,relu2_margin:0.5,silu_deg:31,silu_wide_deg:63,silu_wide_above:20" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-300 "$R/ckks_budget.jsonl"
