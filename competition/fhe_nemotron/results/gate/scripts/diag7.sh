#!/usr/bin/env bash
# Soft-norm margin sweep (domain top = (1 + margin) x the calibrated variance max) on 2x the calibration rows, norms
# alone and with LSQ activations, at alpha=1 with no clamp. diag6.sh: margin 1 -> 6/16 windows dead, margin 3 -> 2/16.
set -euo pipefail
R=$FHE_RUN_DIR
PART=exact:attn+mlp+mamba_silu
python competition/fhe_nemotron/seq_calibrate.py diag --out "$R/report.json" --save-configs \
  --calib-wiki 16 --calib-chat 16 \
  --variant "m3=norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,$PART" \
  --variant "m15=norm:soft,norm_deg:15,norm_newton:1,norm_margin:15,$PART" \
  --variant "m63=norm:soft,norm_deg:15,norm_newton:1,norm_margin:63,$PART" \
  --variant "m63n2=norm:soft,norm_deg:15,norm_newton:2,norm_margin:63,$PART" \
  --variant "a5m15=norm:soft,norm_deg:15,norm_newton:1,norm_margin:15,act:lsq,relu2_deg:5,silu_deg:5,exact:attn" \
  --variant "a5m63=norm:soft,norm_deg:15,norm_newton:1,norm_margin:63,act:lsq,relu2_deg:5,silu_deg:5,exact:attn" \
  --variant "a7m15=norm:soft,norm_deg:15,norm_newton:1,norm_margin:15,act:lsq,relu2_deg:7,silu_deg:7,exact:attn" \
  --variant "a3m15=norm:soft,norm_deg:15,norm_newton:1,norm_margin:15,act:lsq,relu2_deg:3,silu_deg:3,exact:attn"
