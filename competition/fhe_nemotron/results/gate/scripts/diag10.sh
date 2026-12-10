#!/usr/bin/env bash
# P2 stretch, zero-shot on the P1c checkpoint (CKPT): ReLU^2's degree and domain margin (diag9: degree <= 15 is too
# coarse, and degree >= 31 at margin 0.25 overflows on inputs just past the domain), then the full P2 activations with
# SiLU at degree 63 on its own tight margin. Same scoring as diag9.sh.
set -euo pipefail
R=$FHE_RUN_DIR
N=norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,group_margin:15,act:lsq
python competition/fhe_nemotron/seq_calibrate.py diag --model "$CKPT" --revision "" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "r31m1=$N,relu2_deg:31,relu2_margin:1,exact:attn+mamba_silu" \
  --variant "r63m3=$N,relu2_deg:63,relu2_margin:3,exact:attn+mamba_silu" \
  --variant "r127m1=$N,relu2_deg:127,relu2_margin:1,exact:attn+mamba_silu" \
  --variant "r127m3=$N,relu2_deg:127,relu2_margin:3,exact:attn+mamba_silu" \
  --variant "r255m3=$N,relu2_deg:255,relu2_margin:3,exact:attn+mamba_silu" \
  --variant "r63m1s63=$N,relu2_deg:63,relu2_margin:1,silu_deg:63,exact:attn" \
  --variant "r127m3s63=$N,relu2_deg:127,relu2_margin:3,silu_deg:63,exact:attn" \
  --variant "r127m3s127=$N,relu2_deg:127,relu2_margin:3,silu_deg:127,exact:attn"
