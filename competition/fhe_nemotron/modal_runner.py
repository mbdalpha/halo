"""Run one command from this checkout inside the Halo 1.3.1 image on Modal and record its GPU, wall time and cost.

    modal run [--detach] competition/fhe_nemotron/modal_runner.py --gpu H100 --name profile --cmd "python ..."

The checkout is mounted at /workspace and leads PYTHONPATH, so the job runs this branch's code, not the image's Halo.
HF cache, logs and outputs persist on the ``fhe-ws2-gate`` volume under /mnt/fhe (``runs/<name>`` for outputs). Each
job appends one line to ``results/gate/modal_ledger.jsonl``: the in-container wall time, the client-side wall time
(which includes queueing and image pull, so it bounds the bill from above) and a cost estimate at Modal's list rates.
"""

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import modal

# Inside the container Modal imports this file from /root, where the checkout layout does not exist.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
LEDGER = REPO_ROOT / "competition" / "fhe_nemotron" / "results" / "gate" / "modal_ledger.jsonl"
VOLUME_ROOT = "/mnt/fhe"
IMAGES = {
    "hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.1",
    "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.1",
}
# Modal list prices (`modal billing rates`, 2026-12-09), USD per hour; CPU jobs bill 8 cores and 64 GiB.
GPU_RATE_USD_H = {
    "cpu": 8 * 0.0473 + 64 * 0.008,
    "H100": 4.29,
    "H100!": 4.29,
    "H200": 4.99,
    "H200-long": 4.99,
    "B200": 7.49,
}
GPU_TIMEOUT_S = 3 * 3600
# The full training run only; its own --minutes budget stops it well before this.
LONG_TIMEOUT_S = 5 * 3600


def _image(arch: str) -> modal.Image:
    return (
        modal.Image.from_registry(IMAGES[arch])
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "PYTHONUNBUFFERED": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_ROOT}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
                "HALO_DATA_ROOT": VOLUME_ROOT,
                "HALO_IN_CONTAINER": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_dir(
            REPO_ROOT,
            "/workspace",
            ignore=[
                ".git",
                "tests",
                "agent-docs",
                "human-docs",
                "**/__pycache__",
                "**/*.log",
                "competition/fhe_nemotron/results/gate/runs",
            ],
        )
    )


app = modal.App("fhe-ws2-runner")
volume = modal.Volume.from_name("fhe-ws2-gate", create_if_missing=True, version=2)
secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]


def _run(cmd: list[str], name: str) -> dict:
    out_dir = Path(VOLUME_ROOT) / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (Path(VOLUME_ROOT) / "hf").mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(
        ["bash", "-lc", "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1"],
        capture_output=True,
        text=True,
    ).stdout.strip() or "cpu"
    log_path = out_dir / "job.log"
    start = time.time()
    with log_path.open("w") as log:
        log.write(f"$ {shlex.join(cmd)}\n# gpu: {gpu}\n")
        log.flush()
        env = os.environ | {"FHE_RUN_DIR": str(out_dir)}
        proc = subprocess.Popen(
            cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        rc = proc.wait()
    wall = time.time() - start
    with log_path.open("a") as log:
        log.write(f"# rc={rc} wall_s={wall:.1f}\n")
    volume.commit()
    return {"name": name, "gpu": gpu, "rc": rc, "wall_s": round(wall, 1), "out_dir": str(out_dir)}


_COMMON = dict(volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=GPU_TIMEOUT_S)


@app.function(image=_image("hopper"), cpu=8, memory=65536, **_COMMON)
def job_cpu(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("hopper"), gpu="H100", **_COMMON)
def job_h100(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


# "H100!" stops Modal from upgrading the request to an H200, so a timing compares with earlier H100 runs.
@app.function(image=_image("hopper"), gpu="H100!", **_COMMON)
def job_h100_pinned(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("hopper"), gpu="H200", **_COMMON)
def job_h200(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("hopper"), gpu="H200", **(_COMMON | {"timeout": LONG_TIMEOUT_S}))
def job_h200_long(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("blackwell"), gpu="B200", **_COMMON)
def job_b200(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


JOBS = {
    "cpu": job_cpu,
    "H100": job_h100,
    "H100!": job_h100_pinned,
    "H200": job_h200,
    "H200-long": job_h200_long,
    "B200": job_b200,
}


@app.local_entrypoint()
def main(gpu: str, name: str, cmd: str) -> None:
    if gpu not in JOBS:
        raise SystemExit(f"--gpu must be one of {sorted(JOBS)}, got {gpu!r}")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    client_start = time.time()
    result = JOBS[gpu].remote(shlex.split(cmd), name)
    client_wall = time.time() - client_start
    result.update(
        requested=gpu,
        started_utc=started,
        client_wall_s=round(client_wall, 1),
        rate_usd_h=GPU_RATE_USD_H[gpu],
        est_cost_usd=round(client_wall / 3600 * GPU_RATE_USD_H[gpu], 3),
        cmd=cmd,
    )
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as ledger:
        ledger.write(json.dumps(result) + "\n")
    print(json.dumps(result))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])
