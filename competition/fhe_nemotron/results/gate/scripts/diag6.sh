#!/usr/bin/env bash
# Soft (amplitude-bounded) norms, LSQ activations and pow_exp attention with a soft 1/Z on the base weights, each
# calibrated downstream of itself and scored at alpha=1 with no clamp (see diag5.sh for the designs that blew up).
set -euo pipefail
R=$FHE_RUN_DIR
PART=exact:attn+mlp+mamba_silu
ONLY_ATTN=exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay
python competition/fhe_nemotron/seq_calibrate.py diag --out "$R/report.json" --save-configs \
  --variant "s7=norm:soft,norm_deg:7,$PART" \
  --variant "s15=norm:soft,norm_deg:15,$PART" \
  --variant "s7n1=norm:soft,norm_deg:7,norm_newton:1,$PART" \
  --variant "s15n1=norm:soft,norm_deg:15,norm_newton:1,$PART" \
  --variant "s15n1m3=norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,$PART" \
  --variant "a3=norm:soft,norm_deg:15,norm_newton:1,act:lsq,relu2_deg:3,silu_deg:3,exact:attn" \
  --variant "a5=norm:soft,norm_deg:15,norm_newton:1,act:lsq,relu2_deg:5,silu_deg:5,exact:attn" \
  --variant "a7=norm:soft,norm_deg:15,norm_newton:1,act:lsq,relu2_deg:7,silu_deg:7,exact:attn" \
  --variant "t128=attn:pow_exp,attn_deg:128,attn_norm:soft_inv,attn_inv_deg:7,$ONLY_ATTN" \
  --variant "t256i15=attn:pow_exp,attn_deg:256,attn_norm:soft_inv,attn_inv_deg:15,$ONLY_ATTN" \
  --variant "t256static=attn:pow_exp,attn_deg:256,attn_norm:static_count,$ONLY_ATTN" \
  --variant "f1=norm:soft,norm_deg:15,norm_newton:1,act:lsq,relu2_deg:5,silu_deg:5,attn:pow_exp,attn_deg:256,attn_norm:soft_inv,attn_inv_deg:15" \
  --variant "f2=norm:soft,norm_deg:7,norm_newton:1,act:lsq,relu2_deg:3,silu_deg:3,attn:pow_exp,attn_deg:128,attn_norm:soft_inv,attn_inv_deg:7"
