#!/usr/bin/env bash
# The gate's references for the v2 pilots: the stock base model, and the base weights under each pilot's initial
# circuit (calibrated on those base weights, the fairest circuit base can get), on the pilots' eval slices.
set -euo pipefail
R=$FHE_RUN_DIR
P1=/mnt/fhe/runs/${P1_RUN:-pilot2-p1b-norms}/fhe_circuit_config_init.json
P2=/mnt/fhe/runs/${P2_RUN:-pilot2-p2d-allbutattn}/fhe_circuit_config_init.json
python competition/fhe_nemotron/gate_eval.py --out "$R/report.json" --base --circuit "p1=$P1" --circuit "p2=$P2" \
  --score-from 5 --ppl-windows 32 --gsm8k-n 64 --gsm8k-n-plaintext 256
