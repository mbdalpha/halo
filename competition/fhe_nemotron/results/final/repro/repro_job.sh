#!/usr/bin/env bash
# Runs inside the stock Halo 1.3.1 image from a fresh clone (launch.sh puts it at /tmp/clean_clone): the fhe_nemotron
# tests, then run_command.txt twice (cold HF cache, then warm), then a check that every public input of the command
# downloads with no token. Nothing sets PYTHONPATH or HF_HOME for the command, as in the judges' rerun. Outputs land in
# /tmp/repro_out and are copied to the bucket mounted at /artifacts when the script exits.
set -uo pipefail
R=competition/fhe_nemotron/results/final/repro
OUT=/tmp/repro_out
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
finish() {
  local rc=$?
  cp -rf "$OUT"/. /artifacts/ 2>/dev/null || true
  exit "$rc"
}
trap finish EXIT
stamp() { echo "== $(date -u +%FT%TZ) $*"; }
CMD=$(cat "$R/run_command.txt")

stamp "environment"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - "$OUT/env.json" <<'EOF'
import hashlib, json, os, platform, subprocess, sys
import datasets, halo, huggingface_hub, torch, transformers

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

prereg = "competition/fhe_nemotron/eval_data_prereg/fresh_eval_v1.jsonl"
hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
env = {
    "image": os.environ.get("IMAGE"),
    "image_halo_version": next(
        (l.split("=")[1].strip().strip('"') for l in open("/workspace/pyproject.toml") if l.startswith("version")), None
    ),
    "halo_imported_from": halo.__file__,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "huggingface_hub": huggingface_hub.__version__,
    "gpu": torch.cuda.get_device_name(),
    "clone_dir": os.getcwd(),
    "clone_head": git("rev-parse", "HEAD"),
    "expected_commit": os.environ.get("EXPECTED_COMMIT"),
    "clone_untracked_or_modified": len(git("status", "--porcelain").splitlines()),
    "clone_tracked_files": len(git("ls-files").splitlines()),
    "fresh_eval_v1_sha256": hashlib.sha256(open(prereg, "rb").read()).hexdigest(),
    "PYTHONPATH": os.environ.get("PYTHONPATH"),
    "HF_HOME": os.environ.get("HF_HOME"),
    "hf_cache_exists_before_runs": os.path.isdir(os.path.join(hf_home, "hub")),
    "hf_token_set": "HF_TOKEN" in os.environ,
}
json.dump(env, open(sys.argv[1], "w"), indent=2)
print(json.dumps(env, indent=2))
assert env["clone_head"] == env["expected_commit"], "clone is not at the expected commit"
EOF
[ $? -eq 0 ] || exit 1

stamp "pytest competition/fhe_nemotron/tests/"
t0=$(date +%s%N)
env -u HF_TOKEN HF_HOME=/tmp/hf_pytest python -m pytest -q -p no:cacheprovider competition/fhe_nemotron/tests/ \
  --junitxml="$OUT/pytest.xml" 2>&1 | tee "$OUT/pytest.log"
printf '{"rc": %d, "wall_ms": %d}\n' "${PIPESTATUS[0]}" $((($(date +%s%N) - t0) / 1000000)) > "$OUT/pytest_rc.json"

run() {
  stamp "run.command ($1): $CMD"
  local t0 rc
  t0=$(date +%s%N)
  bash -c "$CMD" 2>&1 | tee "$OUT/$1.log"
  rc=${PIPESTATUS[0]}
  mkdir -p "$OUT/$1"
  printf '{"rc": %d, "wall_ms": %d}\n' "$rc" $((($(date +%s%N) - t0) / 1000000)) > "$OUT/$1/timing.json"
  mv "$OUT"/eval_s0.json "$OUT"/eval_s0.responses.jsonl "$OUT/$1/" 2>/dev/null || true
  cat "$OUT/$1/timing.json"
}
run cold
run warm

stamp "public inputs of run.command without a token"
env -u HF_TOKEN HF_HOME=/tmp/hf_notoken python - "$OUT/zero_token.json" "$CMD" <<'EOF'
import json, os, shlex, sys, time
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from competition.fhe_nemotron import eval_fhe

argv = shlex.split(sys.argv[2])
arg = lambda name: argv[argv.index(name) + 1]
t0 = time.perf_counter()
out = {"hf_token_set": "HF_TOKEN" in os.environ, "HF_HOME": os.environ["HF_HOME"]}
tokenizer = AutoTokenizer.from_pretrained(eval_fhe.DEFAULT_BASE_MODEL, revision=eval_fhe.DEFAULT_BASE_REVISION)
tasks = eval_fhe.build_suite(tokenizer, int(arg("--seed")), limit=int(arg("--limit")))
out["public_inputs_loaded"] = {t.name: len(t.items) for t in tasks}
try:
    HfApi(token=False).model_info(arg("--model"), revision=arg("--revision"))
    out["checkpoint_without_token"] = "readable"
except Exception as exc:
    out["checkpoint_without_token"] = type(exc).__name__
out["wall_s"] = round(time.perf_counter() - t0, 1)
json.dump(out, open(sys.argv[1], "w"), indent=2)
print(json.dumps(out, indent=2))
EOF

stamp "done"
ls -la "$OUT" "$OUT/cold" "$OUT/warm"
