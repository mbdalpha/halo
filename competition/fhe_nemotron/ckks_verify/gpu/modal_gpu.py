"""Time the CKKS primitives of ckks_verify on an NVIDIA GPU with HEonGPU (pinned commit).

    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py

HEonGPU and heongpu_bench.cpp are compiled for sm_90 while the image builds; the function runs
the benchmark on one GPU and prints its JSON line and nvidia-smi.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

HEONGPU_COMMIT = "62fa9b92735db2f39952353c9eca87686cb8b9a5"
_BENCH = Path(__file__).resolve().parent / "heongpu_bench.cpp"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "libgmp-dev", "libntl-dev", "libssl-dev", "zlib1g-dev")
    .pip_install("cmake>=4.0", "ninja")
    .run_commands(
        "git clone https://github.com/Alisah-Ozcan/HEonGPU.git /heongpu",
        f"cd /heongpu && git checkout {HEONGPU_COMMIT} && git submodule update --init --recursive",
    )
    .add_local_file(str(_BENCH), "/heongpu/example/bootstrapping/ws5_bench.cpp", copy=True)
    .run_commands(
        "cd /heongpu && sed -i 's|^    5_ckks_session_bootstrapping 5_ckks_session_bootstrapping.cpp|&\\n    ws5_bench ws5_bench.cpp|' "
        "example/bootstrapping/CMakeLists.txt && grep -q ws5_bench example/bootstrapping/CMakeLists.txt",
        "cd /heongpu && cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_CUDA_ARCHITECTURES=90 "
        "-D HEonGPU_BUILD_EXAMPLES=ON",
        "cd /heongpu && cmake --build build --target ws5_bench -j 16",
    )
)
app = modal.App("ws5-gpu-bench", image=image)


@app.function(gpu="H100", timeout=1800)
def bench(args: str = "12 20 5") -> str:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout
    binary = next(Path("/heongpu/build").rglob("ws5_bench"))
    run = subprocess.run([str(binary), *args.split()], capture_output=True, text=True)
    return f"{smi}\nexit={run.returncode}\n{run.stdout[-6000:]}\n{run.stderr[-3000:]}"


@app.local_entrypoint()
def main(args: str = "12 20 5") -> None:
    print(bench.remote(args))
