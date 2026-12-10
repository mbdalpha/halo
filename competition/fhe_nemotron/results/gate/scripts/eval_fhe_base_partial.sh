#!/usr/bin/env bash
# Base-FHE for the partial circuits: eval_fhe.py (WS4) on the stock model, FHE mode, seed 0, under the prefix-5
# medium circuit with attention, ReLU^2 and SiLU held exact (polynomial and static decay).
set -euo pipefail
G=competition/fhe_nemotron/results/gate
R=$FHE_RUN_DIR
python $G/scripts/with_exact_ops.py $G/fhe_circuit_config_medium_prefix5.json $R/partial.json attn,mlp,mamba_silu
python $G/scripts/with_exact_ops.py $G/fhe_circuit_config_medium_prefix5_static.json $R/partial_static.json attn,mlp,mamba_silu
for c in partial partial_static; do
  python competition/fhe_nemotron/eval_fhe.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --seed 0 --mode fhe \
    --preset medium --fhe-config $R/$c.json --out $R/eval_report_$c.json
done
