"""Run one command from this checkout inside the Halo 1.3.1 image on Modal and record its GPU and wall time.

    modal run competition/fhe_nemotron/modal_gate.py --gpu H200 --name tests -- python -m pytest ...

The checkout is mounted at /workspace and leads PYTHONPATH, so the job runs this branch's code. Logs and outputs land
on the ``fhe-ws2-gate`` volume under /mnt/fhe; each job appends one line to the local ledger.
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
GPU_IMAGE = {"cpu": "hopper", "H100": "hopper", "H200": "hopper", "B200": "blackwell"}


def _image(arch: str) -> modal.Image:
    return (
        modal.Image.from_registry(IMAGES[arch])
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "PYTHONUNBUFFERED": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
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
            ignore=[".git", "**/__pycache__", "tests", "**/*.log", "competition/fhe_nemotron/results/gate/runs"],
        )
    )


app = modal.App("fhe-ws2-gate")
volume = modal.Volume.from_name("fhe-ws2-gate", create_if_missing=True, version=2)
secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]


def _run(cmd: list[str], name: str) -> dict:
    log_dir = Path(VOLUME_ROOT) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (Path(VOLUME_ROOT) / "hf").mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(
        ["bash", "-lc", "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1"],
        capture_output=True,
        text=True,
    ).stdout.strip() or "cpu"
    log_path = log_dir / f"{name}.log"
    start = time.time()
    with log_path.open("w") as log:
        log.write(f"$ {shlex.join(cmd)}\n# gpu: {gpu}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
    return {"name": name, "gpu": gpu, "rc": rc, "wall_s": round(wall, 1), "log": str(log_path)}


_COMMON = dict(volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=6 * 3600)


@app.function(image=_image("hopper"), cpu=8, memory=65536, **_COMMON)
def job_cpu(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("hopper"), gpu="H100", **_COMMON)
def job_h100(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("hopper"), gpu="H200", **_COMMON)
def job_h200(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


@app.function(image=_image("blackwell"), gpu="B200", **_COMMON)
def job_b200(cmd: list[str], name: str) -> dict:
    return _run(cmd, name)


JOBS = {"cpu": job_cpu, "H100": job_h100, "H200": job_h200, "B200": job_b200}


@app.local_entrypoint()
def main(gpu: str, name: str, cmd: str) -> None:
    if gpu not in JOBS:
        raise SystemExit(f"--gpu must be one of {sorted(JOBS)}, got {gpu!r}")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result = JOBS[gpu].remote(shlex.split(cmd), name)
    result.update(requested=gpu, started_utc=started, cmd=cmd)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as ledger:
        ledger.write(json.dumps(result) + "\n")
    print(json.dumps(result))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])
