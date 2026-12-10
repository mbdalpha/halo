#!/usr/bin/env bash
# P2 stretch, zero-shot: on the P1c checkpoint (CKPT), keep P1c's norm circuit and make ReLU^2 (P1.5) and/or Mamba SiLU
# (P2) polynomial at rising odd degrees (degree 2^k - 1 fills depth k). Gate's 32 WikiText test windows, alpha=1, no
# clamp; KL is to the checkpoint's own stock ops. Picks the degree to warm-start training from.
set -euo pipefail
R=$FHE_RUN_DIR
N=norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,group_margin:15,act:lsq
python competition/fhe_nemotron/seq_calibrate.py diag --model "$CKPT" --revision "" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "p1=$N,exact:attn+mlp+mamba_silu" \
  --variant "r7=$N,relu2_deg:7,exact:attn+mamba_silu" \
  --variant "r15=$N,relu2_deg:15,exact:attn+mamba_silu" \
  --variant "r31=$N,relu2_deg:31,exact:attn+mamba_silu" \
  --variant "r63=$N,relu2_deg:63,exact:attn+mamba_silu" \
  --variant "r63m1=$N,relu2_deg:63,act_margin:1.0,exact:attn+mamba_silu" \
  --variant "r127=$N,relu2_deg:127,exact:attn+mamba_silu" \
  --variant "s7=$N,silu_deg:7,exact:attn+mlp" \
  --variant "s31=$N,silu_deg:31,exact:attn+mlp" \
  --variant "s63=$N,silu_deg:63,exact:attn+mlp" \
  --variant "r63s63=$N,relu2_deg:63,silu_deg:63,exact:attn" \
  --variant "r127s127=$N,relu2_deg:127,silu_deg:127,exact:attn"
