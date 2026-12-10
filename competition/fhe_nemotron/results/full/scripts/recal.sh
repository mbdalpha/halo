#!/usr/bin/env bash
# Post-training recalibration of the trained checkpoint (CKPT) on the corpus's calib split, downstream of itself, and a
# Pareto sweep of cheaper circuits: P1 with no Newton step or degree-7 norms, P1.5's ReLU^2 at degree 31/63/127, P2's
# SiLU at degree 31/63/127. Judged mode (alpha 1, no clamp); WikiText-103 test ppl and KL to the checkpoint's stock
# ops; each saved circuit's CKKS levels.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
A=act:lsq,relu2_margin:3
python $G/seq_calibrate.py diag --model "$CKPT" --revision "" --corpus "$CORPUS" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p1=$P1" \
  --variant "p1n0=$NORMS,norm_deg:15,norm_newton:0,exact:attn+mlp+mamba_silu" \
  --variant "p1d7=$NORMS,norm_deg:7,norm_newton:1,exact:attn+mlp+mamba_silu" \
  --variant "p1d7n0=$NORMS,norm_deg:7,norm_newton:0,exact:attn+mlp+mamba_silu" \
  --variant "p15r31=$P1_NORMS,$A,relu2_deg:31,exact:attn+mamba_silu" \
  --variant "p15r63=$P1_NORMS,$A,relu2_deg:63,exact:attn+mamba_silu" \
  --variant "p15r127=$P1_NORMS,$A,relu2_deg:127,exact:attn+mamba_silu" \
  --variant "p2s31=$P1_NORMS,$A,relu2_deg:127,silu_deg:31,exact:attn" \
  --variant "p2s63=$P1_NORMS,$A,relu2_deg:127,silu_deg:63,exact:attn" \
  --variant "p2s127=$P1_NORMS,$A,relu2_deg:127,silu_deg:127,exact:attn" \
  --variant "p2n0=$NORMS,norm_deg:15,norm_newton:0,$A,relu2_deg:127,silu_deg:127,exact:attn" \
  ${EXTRA_VARIANTS:-}
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
cat "$R/ckks_budget.jsonl"
