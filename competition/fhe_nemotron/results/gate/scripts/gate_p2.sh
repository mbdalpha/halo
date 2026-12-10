#!/usr/bin/env bash
# Gate eval of the P1c checkpoint (CKPT) under zero-shot P2 and P1.5 circuits recalibrated on it (diag10.sh), next to
# its own P1 circuit (and its stock ops with PLAINTEXT=--plaintext), plus each circuit's CKKS levels. Judged mode:
# alpha=1, no clamp. Env: CKPT, P2 and P15 (circuit configs). Degree-127 activations run through the fused Chebyshev
# kernel; eager Clenshaw kept one GSM8K arm running for over 50 minutes.
set -euo pipefail
export FHE_FUSED_CHEBYSHEV=1
R=$FHE_RUN_DIR
G=competition/fhe_nemotron
P1=$G/results/gate/reports/gate-v2/p1c-recal-fhe-circuit-config.json
python $G/results/gate/scripts/ckks_budget.py "$P1" "$P15" "$P2" > "$R/ckks_budget.jsonl"
cat "$R/ckks_budget.jsonl"
python $G/results/gate/scripts/bench_cheb.py "$P2"
python $G/gate_eval.py --out "$R/report.json" --student "$CKPT" ${PLAINTEXT:-} \
  --circuit "p2=$P2" --circuit "p15=$P15" --circuit "p1=$P1" --no-gsm8k-for p1 \
  --score-from 5 --ppl-windows 32 --gsm8k-n 64 --gsm8k-n-plaintext 256
