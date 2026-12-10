#!/usr/bin/env bash
# Lever 3 step 3: the low-degree circuits on the ReLU^2-equalized 028bf61e (EQ, from equalized.sh; bit-identical stock
# logits), recalibrated downstream of themselves: degree-31 ReLU^2 (margin 1) with degree-31 SiLU everywhere, or with
# the wide SiLU sites (largest input > 20) at degree 127 / 63, the wide-127 one also with P3's staged attention; P2
# (degree 127) recalibrated on EQ for reference. Then gate_eval in judged mode on the wide-127 circuits and P2 (no
# GSM8K), next to EQ's stock-ops plaintext check.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
A=$P1_NORMS,act:lsq,relu2_deg:31,relu2_margin:1,silu_deg:31,silu_margin:0.25
ST=attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2
W=silu_wide_above:20
python $G/seq_calibrate.py diag --model "$EQ" --revision "" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p2=$P1_NORMS,act:lsq,relu2_deg:127,relu2_margin:3,silu_deg:127,exact:attn" \
  --variant "a31=$A,exact:attn" \
  --variant "a31w127=$A,$W,silu_wide_deg:127,exact:attn" \
  --variant "a31w63=$A,$W,silu_wide_deg:63,exact:attn" \
  --variant "a31w127p3=$A,$W,silu_wide_deg:127,$ST" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cut -c1-300 "$R/ckks_budget.jsonl"
python $G/gate_eval.py --model "$MODEL" --revision "$REV" --student "$EQ" --plaintext \
  --circuit "a31w127=$R/fhe_circuit_config_a31w127.json" --circuit "a31w127p3=$R/fhe_circuit_config_a31w127p3.json" \
  --circuit "p2=$R/fhe_circuit_config_p2.json" --no-gsm8k-for p2 \
  --score-from 5 --ppl-windows 32 --arc-n 200 --gsm8k-n 64 --out "$R/gate.json"
