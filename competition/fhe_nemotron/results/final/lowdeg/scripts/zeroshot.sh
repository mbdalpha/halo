#!/usr/bin/env bash
# Lever 3 step 0: degree 15/31 ReLU^2 and SiLU on 028bf61e with no training. act_probe.py measures every activation's
# judged-mode inputs under P2 (range, tails, per-neuron structure, fit error by degree and margin). The diag scores P2
# (degree 127) against degree 31/15 circuits at several domain margins, one activation at a time and both together:
# judged mode (alpha 1, no clamp), WikiText-103 test ppl over 32 windows, KL to the checkpoint's stock ops.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
A=$P1_NORMS,act:lsq
P2=$A,relu2_margin:3,relu2_deg:127,silu_deg:127,exact:attn
R127=relu2_deg:127,relu2_margin:3
python $G/results/final/lowdeg/scripts/act_probe.py --model "$MODEL" --revision "$REV" --spec "$P2" --corpus "$CORPUS" \
  --out "$R/act_probe.json"
python $G/seq_calibrate.py diag --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p2=$P2" \
  --variant "r31m025=$A,relu2_deg:31,relu2_margin:0.25,silu_deg:127,exact:attn" \
  --variant "r31m1=$A,relu2_deg:31,relu2_margin:1,silu_deg:127,exact:attn" \
  --variant "s31m025=$A,$R127,silu_deg:31,silu_margin:0.25,exact:attn" \
  --variant "s31m1=$A,$R127,silu_deg:31,silu_margin:1,exact:attn" \
  --variant "a31m025=$A,relu2_deg:31,relu2_margin:0.25,silu_deg:31,silu_margin:0.25,exact:attn" \
  --variant "a31m1=$A,relu2_deg:31,relu2_margin:1,silu_deg:31,silu_margin:1,exact:attn" \
  --variant "r15m025=$A,relu2_deg:15,relu2_margin:0.25,silu_deg:127,exact:attn" \
  --variant "s15m025=$A,$R127,silu_deg:15,silu_margin:0.25,exact:attn" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-300 "$R/ckks_budget.jsonl"
