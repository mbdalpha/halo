#!/usr/bin/env bash
# The full 2,000-step Halo-native run inside the stock Halo 1.3.1 image on HF Jobs (1x H200), launched with
#   ARTIFACTS=mbdalpha/jobs-artifacts/halo-native-full bash .../hf_job.sh full_train.sh h200 4h
# The job's disk is wiped at exit, so it trains to $OUT (which Halo needs empty; the job's own files go to $JOBD)
# and pushes out as it goes. checkpoint-1000 (a backup) and then
# checkpoint-2000 are committed to the private branch `halo-native` of mbdalpha/nemotron-3-nano-4b-fhe (hub_push.py;
# main is never written). fhe_steps.jsonl, the log history, trainer_state.json, the checkpoint check and this job's log
# are copied to the private bucket mounted at /artifacts every 10 minutes and at the end.
set -euo pipefail
OUT=${OUT:-/tmp/halo_fhe_run}
JOBD=${JOBD:-/tmp/halo_fhe_job}
ART=/artifacts
RECIPE=competition/fhe_nemotron/configs/halo_fhe_nemotron4b.yaml
S=competition/fhe_nemotron/results/halo_native/scripts
mkdir -p "$JOBD" "$ART"
exec > >(tee -a "$JOBD/job.log") 2>&1

sync_out() {
  cp -f "$JOBD"/* "$OUT"/fhe_steps.jsonl "$ART"/ 2>/dev/null || true
  local last
  last=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1) || true
  [ -n "$last" ] && [ -f "$last/trainer_state.json" ] && cp -f "$last/trainer_state.json" "$ART/trainer_state.json"
  true
}
WATCH=
# Job 6b1c66e0 exited 1 after "== done": the trap's kill of the already-stopped watcher set the exit status.
trap 'status=$?; [ -n "$WATCH" ] && kill "$WATCH" 2>/dev/null; sync_out; exit $status' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /tmp | tail -1
python -c "import json, halo, huggingface_hub, torch, transformers; print(json.dumps({'halo_path': halo.__file__, \
'torch': torch.__version__, 'transformers': transformers.__version__, 'huggingface_hub': huggingface_hub.__version__}))"
python "$S/hub_push.py" prepare | tee "$JOBD/hub_prepare.json"
sync_out  # an early check that the bucket mount takes writes

# Background: copy progress out every 10 minutes; commit checkpoint-1000 once its trainer state is written (the last
# file a save writes).
(
  pushed=0
  while true; do
    sleep 60
    if [ "$pushed" = 0 ] && [ -f "$OUT/checkpoint-1000/trainer_state.json" ]; then
      sleep 30
      if python "$S/hub_push.py" checkpoint "$OUT/checkpoint-1000" --step 1000 --out "$JOBD/hub_step1000.json"; then
        pushed=1
      else
        pushed=failed
      fi
      sync_out
    fi
    [ $(( $(date +%s) / 60 % 10 )) = 0 ] && sync_out
  done
) &
WATCH=$!

python -m competition.fhe_nemotron.halo_fhe_distill "$RECIPE" --output_dir="$OUT"
kill "$WATCH" 2>/dev/null || true

FINAL=$OUT/checkpoint-2000
[ -f "$JOBD/hub_step1000.json" ] || echo "WARNING: the step-1000 backup was not committed"
python "$S/hub_push.py" checkpoint "$FINAL" --step 2000 --out "$JOBD/hub_step2000.json"
python -c "import json, sys; [print(json.dumps(r)) for r in json.load(open(sys.argv[1]))['log_history']]" \
  "$FINAL/trainer_state.json" > "$JOBD/log_history.jsonl"
ls -la "$FINAL"
sync_out
python "$S/verify_checkpoint.py" "$FINAL" --out "$JOBD/verify.json" || echo "WARNING: verify_checkpoint failed"
sync_out
echo "== done"
