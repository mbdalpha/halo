#!/usr/bin/env bash
# Fairness control: the base model under the P1 and P2 recipes calibrated on its own activations (the same corpus calib
# split, 128 rows and recipe strings as results/full/scripts/recal.sh; 128 rows need an H200, as there), then
# eval_fhe.py seed 0 under each.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
A=act:lsq,relu2_margin:3
python $G/seq_calibrate.py diag --corpus "$CORPUS" --out "$R/report.json" --save-configs --ppl-windows 32 \
  --variant "p1self=$P1" \
  --variant "p2self=$P1_NORMS,$A,relu2_deg:127,silu_deg:127,exact:attn"
# seq_calibrate records a failed variant in its report and exits 0.
ls "$R"/fhe_circuit_config_p1self.json "$R"/fhe_circuit_config_p2self.json
for c in "$R"/fhe_circuit_config_*.json; do
  python $G/results/gate/scripts/ckks_budget.py "$c"
done > "$R/ckks_budget.jsonl"
for name in p1self p2self; do
  python $G/eval_fhe.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --seed 0 --mode fhe \
    --fhe-config "$R/fhe_circuit_config_$name.json" --out "$R/base_s0_$name.json"
done
