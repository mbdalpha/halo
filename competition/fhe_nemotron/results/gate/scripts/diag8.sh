#!/usr/bin/env bash
# Post-training recalibration of a pilot checkpoint (CKPT) with wider margins on the Mamba gated group norms, which
# probe_dead_windows.py found leaving their domain on rare tokens. Gate's 32 WikiText test windows, alpha=1, no clamp;
# KL is to the checkpoint's own stock ops.
set -euo pipefail
R=$FHE_RUN_DIR
P1=norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,exact:attn+mlp+mamba_silu
python competition/fhe_nemotron/seq_calibrate.py diag --model "$CKPT" --revision "" --out "$R/report.json" \
  --save-configs --ppl-windows 32 \
  --variant "g3=$P1" \
  --variant "g15=$P1,group_margin:15" \
  --variant "g63=$P1,group_margin:63" \
  --variant "b7g15=norm:soft,norm_deg:15,norm_newton:1,norm_margin:7,group_margin:15,exact:attn+mlp+mamba_silu"
