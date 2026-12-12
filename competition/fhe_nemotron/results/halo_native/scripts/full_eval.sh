#!/usr/bin/env bash
# Job 2 of the Halo-native run, in the stock Halo 1.3.1 image on HF Jobs (1x H200). WEIGHTS is the `halo-native`
# commit that holds checkpoint-2000.
#   1. Calibrate P1, P2 and P3 downstream of themselves on 128 corpus calib rows: P1 and P2 as
#      results/full/scripts/recal.sh's p1 and p2s127, P3 as results/final/p3/scripts/diag_staged.sh's st2. Then commit
#      them to `halo-native` (hub_push.py circuits).
#   2. eval_fhe.py at seed 0 for stock ops + P1 (one load), P2 and P3 (results/final/scripts/eval_seeds.sh).
#   3. Stock IFEval over all 510 gradable items, the 264 held-out items included, as IFEVAL_RECOVERY.md round 3 scored
#      them (recovery.py screen --heldout, batch 128): this checkpoint (soup:0) and base (soup:1) in one screen.
#   4. Seeds 1 and 2 as in step 2.
#   5. 028bf61e in the same IFEval screen, if time is left.
# Each step's outputs are copied to the private bucket at /artifacts as it finishes.
set -euo pipefail
: "${WEIGHTS:?set WEIGHTS to the halo-native commit of checkpoint-2000}"
OUT=${OUT:-/tmp/halo_eval}
ART=/artifacts
source competition/fhe_nemotron/results/full/scripts/common.sh
S=$G/results/halo_native/scripts
export FHE_FUSED_CHEBYSHEV=1
MODEL=mbdalpha/nemotron-3-nano-4b-fhe
A=act:lsq,relu2_margin:3
P2=$P1_NORMS,$A,relu2_deg:127,silu_deg:127,exact:attn
P3=$P1_NORMS,$A,relu2_deg:127,silu_deg:127,attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2
mkdir -p "$OUT/calib" "$OUT/eval" "$OUT/ifeval" "$ART"
exec > >(tee -a "$OUT/job.log") 2>&1
sync_out() { cp -rf "$OUT"/. "$ART"/ 2>/dev/null || true; }
trap sync_out EXIT
stamp() { echo "== $(date -u +%FT%TZ) $*"; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CKPT=$(python -c "import sys; from huggingface_hub import snapshot_download; \
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))" "$MODEL" "$WEIGHTS")
ls -la "$CKPT"

stamp "1. calibrate"
python $G/seq_calibrate.py diag --model "$MODEL" --revision "$WEIGHTS" --corpus "$CORPUS" --out "$OUT/calib/report.json" \
  --save-configs --ppl-windows 32 --variant "p1=$P1" --variant "p2=$P2" --variant "p3=$P3"
for n in p1 p2 p3; do
  python $G/results/gate/scripts/ckks_budget.py "$OUT/calib/fhe_circuit_config_$n.json"
done > "$OUT/calib/ckks_budget.jsonl"
cut -c1-300 "$OUT/calib/ckks_budget.jsonl"
sha256sum "$OUT"/calib/fhe_circuit_config_*.json
python $S/hub_push.py circuits --weights "$WEIGHTS" --out "$OUT/hub_circuits.json" \
  p1="$OUT/calib/fhe_circuit_config_p1.json" p2="$OUT/calib/fhe_circuit_config_p2.json" \
  p3="$OUT/calib/fhe_circuit_config_p3.json"
sync_out

CIRCUITS="p1=$OUT/calib/fhe_circuit_config_p1.json p2=$OUT/calib/fhe_circuit_config_p2.json p3=$OUT/calib/fhe_circuit_config_p3.json"
run_seed() {
  stamp "eval seed $1"
  env FHE_RUN_DIR="$OUT/eval" MODEL="$MODEL" REVISION="$WEIGHTS" TAG=halo SEEDS="$1" STOCK=1 CIRCUITS="$CIRCUITS" \
    bash $G/results/final/scripts/eval_seeds.sh
  sync_out
}
run_seed 0

stamp "3. IFEval held-out screen"
python $G/results/final/recovery/scripts/recovery.py screen --heldout --trained "$CKPT" --out "$OUT/ifeval" \
  --p1 "$P1" --corpus "$CORPUS" ref:soup:0 ref:soup:1
sync_out

run_seed 1
run_seed 2

stamp "5. 028bf61e in the same IFEval screen"
REF=$(python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('$MODEL', revision='028bf61efe95ac2543b7d01eaa7e7c9d4381da48'))")
python $G/results/final/recovery/scripts/recovery.py screen --heldout --trained "$CKPT" --out "$OUT/ifeval" \
  --p1 "$P1" --corpus "$CORPUS" "ref:ckpt:$REF"
sync_out
stamp "done"
