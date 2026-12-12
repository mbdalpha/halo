#!/usr/bin/env bash
# Run one script of this folder on HF Jobs, in the stock Halo 1.3.1 image, on a commit's code mounted at /code:
#   bash competition/fhe_nemotron/results/halo_native/scripts/hf_job.sh <script.sh> <flavor> <timeout> [commit]
# HF_TOKEN must hold a token with job.write and read access to the private corpus. Extra environment for the script
# goes in JOB_ENV ("-e KEY=VALUE ..."), extra repo paths for /code in EXTRA_PATHS. ARTIFACTS=<bucket path> mounts that
# private bucket path read-write at /artifacts. Prints the job id; follow it with `hf jobs logs <id>`.
set -euo pipefail
SCRIPT=$1 FLAVOR=$2 TIMEOUT=$3 COMMIT=$(git rev-parse "${4:-HEAD}")
G=competition/fhe_nemotron
STAGE=$(mktemp -d)
# shellcheck disable=SC2046
git archive "$COMMIT" $(git ls-tree --name-only "$COMMIT" "$G/" | grep '\.py$') "$G/configs" "$G/tests" \
  "$G/results/full/train/pilot-meta.json" "$G/results/halo_native/scripts" ${EXTRA_PATHS:-} | tar -x -C "$STAGE"
# shellcheck disable=SC2086
uvx --from 'huggingface_hub>=1.8.0' hf jobs run --detach ${DRY_RUN:+--dry-run} \
  --name "halo-fhe-${SCRIPT%.sh}" --label "commit=${COMMIT:0:12}" \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN \
  -e PYTHONPATH=/code:/workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e HF_HOME=/tmp/hf \
  -e TOKENIZERS_PARALLELISM=false -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${JOB_ENV:-} \
  ${ARTIFACTS:+-v "hf://buckets/$ARTIFACTS:/artifacts:rw"} \
  -v "$STAGE:/code" public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  bash -lc "cd /code && bash $G/results/halo_native/scripts/$SCRIPT"
