"""Run the CKKS block verification on a Modal CPU container.

    modal run competition/fhe_nemotron/ckks_verify/modal_app.py::check
    modal run competition/fhe_nemotron/ckks_verify/modal_app.py::verify --args "--layers 0,1,12"

``verify`` runs ``verify_ckks_blocks.py`` in the container and copies its receipt and
log back under ``competition/fhe_nemotron/results/ckks/``.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent
_REMOTE_REPO = "/repo"
_REMOTE_PKG = f"{_REMOTE_REPO}/competition/fhe_nemotron"
_GO_VERSION = "1.24.11"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "ca-certificates", "git")
    .run_commands(
        f"wget -q https://go.dev/dl/go{_GO_VERSION}.linux-amd64.tar.gz -O /tmp/go.tgz",
        "tar -C /usr/local -xzf /tmp/go.tgz && rm /tmp/go.tgz",
    )
    .env({"PATH": "/usr/local/go/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "GOFLAGS": "-mod=mod"})
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==5.26.0", "safetensors", "numpy", "huggingface_hub")
    .add_local_file(str(_HERE / "go.mod"), "/gomod/go.mod", copy=True)
    .add_local_file(str(_HERE / "go.sum"), "/gomod/go.sum", copy=True)
    .run_commands("cd /gomod && go mod download")
    .add_local_dir(
        str(_PKG),
        _REMOTE_PKG,
        ignore=["results/**", "writeup/**", "eval_data_prereg/**", "**/__pycache__/**"],
    )
)

hf_cache = modal.Volume.from_name("ws5-ckks-hf-cache", create_if_missing=True)
app = modal.App("ws5-ckks-verify", image=image)


@app.function(cpu=8, memory=16384, timeout=3600)
def go_check() -> str:
    cmd = "go version && go vet ./... && go test -count=1 -v -timeout 50m ./..."
    proc = subprocess.run(
        ["bash", "-c", cmd], cwd=f"{_REMOTE_PKG}/ckks_verify", capture_output=True, text=True
    )
    return f"exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}"


@app.function(cpu=16, memory=98304, timeout=4 * 3600, volumes={"/hf": hf_cache})
def run_verify(args: str) -> dict[str, str]:
    out_dir = Path("/tmp/ckks_out")
    cmd = [
        "python",
        f"{_REMOTE_PKG}/verify_ckks_blocks.py",
        "--work-dir",
        "/tmp/ckks_work",
        "--out-dir",
        str(out_dir),
        *shlex.split(args),
    ]
    proc = subprocess.run(
        cmd,
        cwd=_REMOTE_REPO,
        env={"PATH": "/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin", "HF_HOME": "/hf", "GOFLAGS": "-mod=mod", "HOME": "/root"},
        capture_output=True,
        text=True,
    )
    hf_cache.commit()
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {}
    files["modal_run.log"] = f"$ {shlex.join(cmd)}\nexit={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    return files


@app.local_entrypoint()
def check() -> None:
    print(go_check.remote())


def _local_git_state() -> dict[str, object]:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=_PKG, capture_output=True, text=True).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", ".")),
        "note": "working tree uploaded to Modal at this commit",
    }


@app.local_entrypoint()
def verify(
    args: str = "--layers 0,1,12",
    cpu: float = 16,
    memory_mib: int = 98304,
    dest: str = str(_PKG / "results" / "ckks"),
) -> None:
    git_state = _local_git_state()
    files = run_verify.with_options(cpu=cpu, memory=memory_mib).remote(args)
    receipts = [n for n in files if n.startswith("receipt_")]
    tag = receipts[0][len("receipt_") : -len(".json")] if receipts else "failed"
    files[f"modal_{tag}.log"] = files.pop("modal_run.log")
    Path(dest).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name in receipts:
            receipt = json.loads(text)
            receipt["git"] = git_state
            receipt["host"]["runner"] = f"Modal CPU container, cpu={cpu}, memory_mib={memory_mib}"
            text = json.dumps(receipt, indent=2) + "\n"
        (Path(dest) / name).write_text(text)
        print(f"wrote {Path(dest) / name}")
    print(files[f"modal_{tag}.log"][-6000:])
