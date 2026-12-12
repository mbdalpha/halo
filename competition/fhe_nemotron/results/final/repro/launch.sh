#!/usr/bin/env bash
# Starts the clean-clone check on HF Jobs (1x H200, stock Halo 1.3.1 image). A shallow bare clone of COMMIT goes to
# the job as one tar, the job clones it into /tmp/clean_clone and runs repro_job.sh from that clone, so only files
# tracked at COMMIT exist there and no GitHub token leaves this machine.
#   bash competition/fhe_nemotron/results/final/repro/launch.sh [commit]
# HF_TOKEN must hold a token with job.write and read access to the private checkpoint. The job writes to the private
# bucket path $ARTIFACTS (default mbdalpha/jobs-artifacts/repro-clean-clone/<commit 12>). Prints the job id.
set -euo pipefail
COMMIT=$(git rev-parse "${1:-HEAD}")
ARTIFACTS=${ARTIFACTS:-mbdalpha/jobs-artifacts/repro-clean-clone/${COMMIT:0:12}}
IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.1
STAGE=$(mktemp -d)
git init -q --bare "$STAGE/repo.git"
git -C "$STAGE/repo.git" fetch -q --depth 1 "file://$(git rev-parse --show-toplevel)" "$COMMIT"
git -C "$STAGE/repo.git" update-ref refs/heads/repro "$COMMIT"
git -C "$STAGE/repo.git" symbolic-ref HEAD refs/heads/repro
mkdir "$STAGE/code"
tar -C "$STAGE" -cf "$STAGE/code/repo.tar" repo.git
uvx --from 'huggingface_hub>=1.8.0' hf jobs run --detach \
  --name halo-fhe-repro --label "commit=${COMMIT:0:12}" --flavor h200 --timeout 45m --secrets HF_TOKEN \
  -e EXPECTED_COMMIT="$COMMIT" -e IMAGE="$IMAGE" -e PYTHONUNBUFFERED=1 \
  -v "hf://buckets/$ARTIFACTS:/artifacts:rw" -v "$STAGE/code:/code" "$IMAGE" -- \
  bash -lc 'tar --no-same-owner -xf /code/repo.tar -C /tmp && git clone -q /tmp/repo.git /tmp/clean_clone && cd /tmp/clean_clone &&
    bash competition/fhe_nemotron/results/final/repro/repro_job.sh'
