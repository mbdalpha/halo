"""Run ckks_verify's circuits on an NVIDIA GPU with HEonGPU (pinned commit) on Modal.

    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::bench
    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::verify_all

``bench`` times single CKKS primitives (heongpu_bench.cpp). ``verify_all`` exports the fixtures
on the container's CPU, runs ws5_gpu_verify (per-block layers 0, 1, 12 and the one-token stack of
layers 0-3) on the GPU, compares the decrypted outputs with the PyTorch student and copies the
receipts back under competition/fhe_nemotron/results/ckks/. Only HF_TOKEN is forwarded.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import modal

HEONGPU_COMMIT = "62fa9b92735db2f39952353c9eca87686cb8b9a5"
JSON_HPP = "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent.parent
_REMOTE_PKG = "/repo/competition/fhe_nemotron"
_EXAMPLES = "/heongpu/example/bootstrapping"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "libgmp-dev", "libntl-dev", "libssl-dev", "zlib1g-dev", "wget")
    .pip_install("cmake>=4.0", "ninja")
    .run_commands(
        "git clone https://github.com/Alisah-Ozcan/HEonGPU.git /heongpu",
        f"cd /heongpu && git checkout {HEONGPU_COMMIT} && git submodule update --init --recursive",
        "cd /heongpu && cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_CUDA_ARCHITECTURES=90 "
        "-D HEonGPU_BUILD_EXAMPLES=ON && cmake --build build --target heongpu -j 16",
        f"wget -q {JSON_HPP} -O {_EXAMPLES}/json.hpp",
    )
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==5.26.0", "safetensors", "numpy", "huggingface_hub")
    .add_local_file(str(_HERE / "heongpu_bench.cpp"), f"{_EXAMPLES}/ws5_bench.cpp", copy=True)
    .add_local_file(str(_HERE / "ws5_gpu_verify.cpp"), f"{_EXAMPLES}/ws5_gpu_verify.cpp", copy=True)
    .run_commands(
        f"cd /heongpu && sed -i 's|^    5_ckks_session_bootstrapping 5_ckks_session_bootstrapping.cpp|&\\n    "
        f"ws5_bench ws5_bench.cpp\\n    ws5_gpu_verify ws5_gpu_verify.cpp|' {_EXAMPLES}/CMakeLists.txt",
        "cd /heongpu && cmake -S . -B build && cmake --build build --target ws5_bench ws5_gpu_verify -j 16",
    )
    .add_local_dir(str(_PKG), _REMOTE_PKG, ignore=["results/**", "writeup/**", "eval_data_prereg/**", "**/__pycache__/**"])
)
hf_cache = modal.Volume.from_name("ws5-ckks-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {})
app = modal.App("ws5-gpu", image=image)


def _binary(name: str) -> Path:
    return next(Path("/heongpu/build").rglob(name))


@app.function(gpu="H100", timeout=1800)
def bench(args: str = "12 20 5") -> str:
    run = subprocess.run([str(_binary("ws5_bench")), *args.split()], capture_output=True, text=True)
    return f"exit={run.returncode}\n{run.stdout[-6000:]}\n{run.stderr[-3000:]}"


@app.function(gpu="H100", cpu=8, memory=65536, timeout=3 * 3600, volumes={"/hf": hf_cache}, secrets=[hf_secret])
def run_verify(args: str) -> dict[str, str]:
    out_dir = Path("/tmp/ckks_out")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--backend", "heongpu", "--gpu-binary",
           str(_binary("ws5_gpu_verify")), "--work-dir", "/tmp/ckks_work", "--out-dir", str(out_dir), *shlex.split(args)]
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                          env={**os.environ, "HF_HOME": "/hf", "PYTHONPATH": "/repo"})
    hf_cache.commit()
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {}
    files["modal_run.log"] = (f"$ {shlex.join(cmd)}\nnvidia-smi: {smi}\nexit={proc.returncode}\n--- stdout ---\n"
                              f"{proc.stdout[-20000:]}\n--- stderr ---\n{proc.stderr[-20000:]}")
    files["nvidia_smi"] = smi
    return files


RUNS = ("--layers 0,1,12", "--layers 0,1,2,3 --stack")


def _save(files: dict[str, str], dest: Path, gpu_type: str) -> None:
    smi = files.pop("nvidia_smi")
    receipts = [n for n in files if n.startswith("receipt_")]
    tag = receipts[0][len("receipt_"):-len(".json")] if receipts else f"failed-{len(files)}"
    files[f"modal_{tag}.log"] = files.pop("modal_run.log")
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name in receipts:
            receipt = json.loads(text)
            receipt["host"]["runner"] = f"Modal GPU container gpu={gpu_type} ({smi}), cpu=8, memory_mib=65536"
            text = json.dumps(receipt, indent=2) + "\n"
        (dest / name).write_text(text)
        print(f"wrote {dest / name}")
    print(files[f"modal_{tag}.log"][-3000:])


@app.local_entrypoint()
def verify_all(dest: str = str(_PKG / "results" / "ckks"), extra: str = "", gpu: str = "H100") -> None:
    fn = run_verify.with_options(gpu=gpu)
    calls = [fn.spawn(f"{run} {extra}".strip()) for run in RUNS]
    for call in calls:
        _save(call.get(), Path(dest), gpu)


@app.local_entrypoint()
def verify(args: str = "--layers 0,1,2 --tiny", dest: str = "/tmp/ws5/gpu_out", gpu: str = "H100") -> None:
    _save(run_verify.with_options(gpu=gpu).remote(args), Path(dest), gpu)
