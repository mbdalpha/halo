#!/usr/bin/env bash
# Calibrate the P3 circuit with static $TARGET norms (STATIC overrides the static keys, e.g.
# "static:group,keep_soft:0"), and plain P3 unless NO_P3 is set, on $CKPT (a checkpoint dir, or a Hub repo at $REV),
# scoring each as sweep.sh does, into $R/${OUT:-calib}. 128 corpus calib rows need an H200. judge.sh then scores the
# saved circuits on an H100.
set -euo pipefail
R=$FHE_RUN_DIR
source competition/fhe_nemotron/results/final/normfree/scripts/common.sh
D=$R/${OUT:-calib}
VARIANTS=(--variant "static=$P3,${STATIC:-static:$TARGET}")
[ -n "${NO_P3:-}" ] || VARIANTS=(--variant "p3=$P3" "${VARIANTS[@]}")
python $G/seq_calibrate.py diag --model "$CKPT" --revision "${REV:-}" --corpus "$CORPUS" --out "$D/report.json" \
  --save-configs --ppl-windows 64 --kl-rows 8 "${VARIANTS[@]}"
python $G/results/gate/scripts/ckks_budget.py "$D"/fhe_circuit_config_*.json > "$D/ckks_budget.jsonl"
