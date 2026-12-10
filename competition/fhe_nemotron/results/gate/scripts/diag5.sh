#!/usr/bin/env bash
# Norm / activation / attention designs on the base weights, each calibrated downstream of itself (seq_calibrate) and
# scored at alpha=1 with no clamp: WikiText-103 test ppl (16 windows), KL to stock on held-out chats, out-of-range.
set -euo pipefail
R=$FHE_RUN_DIR
PART=exact:attn+mlp+mamba_silu
python competition/fhe_nemotron/seq_calibrate.py diag --out "$R/report.json" --save-configs \
  --variant "n_static=norm:static,$PART" \
  --variant "n_newton1=norm:newton1,$PART" \
  --variant "n_newton2=norm:newton2,$PART" \
  --variant "n_cheb7=norm:cheb,norm_deg:7,$PART" \
  --variant "n_cheb15=norm:cheb,norm_deg:15,$PART" \
  --variant "a_lsq3=norm:static,act:lsq,relu2_deg:3,silu_deg:3,exact:attn" \
  --variant "a_lsq5=norm:static,act:lsq,relu2_deg:5,silu_deg:5,exact:attn" \
  --variant "a_cheb7=norm:static,act:cheb,relu2_deg:7,silu_deg:7,exact:attn" \
  --variant "a_lsq3_newton1=norm:newton1,act:lsq,relu2_deg:3,silu_deg:3,exact:attn" \
  --variant "att_pow32_only=attn:pow_exp,attn_deg:32,exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay" \
  --variant "att_chebinv_only=attn:bounded_poly_exp,attn_norm:poly_inv,attn_B:16,exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay" \
  --variant "f_pow16=norm:static,act:lsq,attn:pow_exp,attn_deg:16" \
  --variant "f_pow32=norm:static,act:lsq,attn:pow_exp,attn_deg:32" \
  --variant "f_pow64=norm:static,act:lsq,attn:pow_exp,attn_deg:64"
