#!/usr/bin/env bash
# P3-Selective seed-0 probe, in two jobs.
#   p3_selective.sh calib (H200: P3's 128-row calibration needs more than an H100's 80 GiB, as P3's own did):
#     P3's recipe (diag_staged.sh's st2) with poly_selective Mamba decay (degree 7, per-head u domain = observed range
#     widened by 25% of its width at each end) on 028bf61e, calibrated downstream of itself on the same 128 corpus
#     rows; with CONTROL=1, P3 itself recalibrated beside it; with STABILITY=1, the stable (|P_h| <= 1 on its domain)
#     and degree-15 variants, the first finite of p3sel, p3sel_st, p3sel_d15, p3sel_d15st being the one scored.
#   p3_selective.sh eval <circuit config> (H100!): the circuit judged (alpha 1, no clamp, unclamped signed-log prefill
#     scan) on p3_exact_ops.py's seed-0 items.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
P3=$P1_NORMS,act:lsq,relu2_margin:3,relu2_deg:127,silu_deg:127
P3=$P3,attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2
SEL=decay:poly_selective,decay_deg:7,decay_margin:0.25
case "$1" in
  calib)
    python $G/seq_calibrate.py diag --model "$MODEL" --revision "$REV" --corpus "$CORPUS" --out "$R/report.json" \
      --save-configs --ppl-windows 32 --variant "p3sel=$P3,$SEL" ${CONTROL:+--variant "p3=$P3"} \
      ${STABILITY:+--variant "p3sel_st=$P3,$SEL,decay_stable:1" --variant "p3sel_d15=$P3,$SEL,decay_deg:15" \
                   --variant "p3sel_d15st=$P3,$SEL,decay_deg:15,decay_stable:1"}
    for c in "$R"/fhe_circuit_config_*.json; do
      python $G/results/gate/scripts/ckks_budget.py "$c"
    done > "$R/ckks_budget.jsonl"
    cut -c1-400 "$R/ckks_budget.jsonl"
    ;;
  eval)
    python $G/results/final/scripts/p3_selective_eval.py --model "$MODEL" --revision "$REV" --fhe-config "$2" --out "$R"
    ;;
  *)
    echo "usage: $0 calib | eval <circuit config>" >&2
    exit 2
    ;;
esac
