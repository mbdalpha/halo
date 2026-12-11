"""Run ckks_verify's circuits on an NVIDIA GPU with HEonGPU (pinned commit) on Modal.

    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::bench
    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::export_check --args "--layers 0,1,12 --attn-decode"
    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::campaign --runs "<args>;<args>"
    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::verify --spec "<args> --fixtures-from /fix/<tag>/fixtures_<tag>"
    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::tests

``bench`` times single CKKS primitives (heongpu_bench.cpp). ``export_check`` exports fixtures on a
CPU container and reports the PyTorch reference (no CKKS). ``campaign`` runs verify_ckks_blocks
once per ``;``-separated argument string, strictly one container at a time: it exports the fixtures
on a CPU container, then runs ws5_gpu_verify on one GPU, compares the decrypted outputs with the
PyTorch student and copies the receipts back under competition/fhe_nemotron/results/ckks/. ``verify``
re-runs only the GPU step on fixtures an earlier campaign exported. Never
more than one GPU container: the workspace's GPU limit is shared, so nothing here fans out.

WS2's runs volume is mounted read-only at /mnt/fhe (the P1c checkpoint is
/mnt/fhe/runs/pilot2-p1c-norms/checkpoint) and WS2's P1c and P2 circuit configs are shipped at P1C_CONFIG and P2_CONFIG,
the full-training circuits at /cfg/final-<p2|p2n0>-fhe-circuit-config.json, and the all-polynomial P3 circuit at
/cfg/final-p3-fhe-circuit-config.json.
Only HF_TOKEN is forwarded; without it the checkpoint loads offline from the hf-cache volume.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import modal

HEONGPU_COMMIT = "62fa9b92735db2f39952353c9eca87686cb8b9a5"
JSON_HPP = "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent.parent
_REMOTE_PKG = "/repo/competition/fhe_nemotron"
_EXAMPLES = "/heongpu/example/bootstrapping"
P1C_CONFIG = "/cfg/p1c-recal-fhe-circuit-config.json"
P2_CONFIG = "/cfg/p2-fhe-circuit-config.json"
FINAL_CONFIGS = ("p2", "p2n0")  # /cfg/final-<name>-fhe-circuit-config.json: WS2's full-training circuits (results/full)
P3_CONFIG = "/cfg/final-p3-fhe-circuit-config.json"  # every op polynomial, staged attention (results/final/p3)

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
    .add_local_file(str(_HERE / "ws5_jit.hpp"), f"{_EXAMPLES}/ws5_jit.hpp", copy=True)
    .add_local_file(str(_HERE / "ws5_jit.cu"), f"{_EXAMPLES}/ws5_jit.cu", copy=True)
    .run_commands(
        f"cd /heongpu && sed -i 's|^    5_ckks_session_bootstrapping 5_ckks_session_bootstrapping.cpp|&\\n    "
        f"ws5_bench ws5_bench.cpp\\n    ws5_gpu_verify ws5_gpu_verify.cpp|' {_EXAMPLES}/CMakeLists.txt",
        f"printf '\\ntarget_sources(ws5_gpu_verify PRIVATE ws5_jit.cu)\\n' >> {_EXAMPLES}/CMakeLists.txt",
        "cd /heongpu && cmake -S . -B build && cmake --build build --target ws5_bench ws5_gpu_verify -j 16",
    )
    .add_local_dir(str(_PKG), _REMOTE_PKG, ignore=["results/**", "writeup/**", "eval_data_prereg/**", "**/__pycache__/**"])
    .add_local_file(str(_PKG / "results/gate/reports/gate-v2/p1c-recal-fhe-circuit-config.json"), P1C_CONFIG)
    .add_local_file(str(_PKG / "results/gate/reports/gate-p2/p2-fhe-circuit-config.json"), P2_CONFIG)
)
for _name in FINAL_CONFIGS:
    image = image.add_local_file(str(_PKG / f"results/full/{_name}-fhe-circuit-config.json"),
                                 f"/cfg/final-{_name}-fhe-circuit-config.json")
image = image.add_local_file(str(_PKG / "results/final/p3/p3-fhe-circuit-config.json"), P3_CONFIG)
hf_cache = modal.Volume.from_name("ws5-ckks-hf-cache", create_if_missing=True)
fixtures = modal.Volume.from_name("ws5-ckks-fixtures", create_if_missing=True)
ws2_runs = modal.Volume.from_name("fhe-ws2-gate").read_only()
# Without a token the private checkpoint loads from the hf-cache volume only.
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN")
                                   else {"HF_HUB_OFFLINE": "1"})
app = modal.App(os.environ.get("WS5_MODAL_APP", "ws5-gpu"), image=image)


def _binary(name: str) -> Path:
    return next(Path("/heongpu/build").rglob(name))


@app.function(gpu="H100", timeout=1800)
def bench(args: str = "12 20 5") -> str:
    run = subprocess.run([str(_binary("ws5_bench")), *args.split()], capture_output=True, text=True)
    return f"exit={run.returncode}\n{run.stdout[-6000:]}\n{run.stderr[-3000:]}"


def _verify(args: list[str], gpu_binary: bool, work_dir: str = "/tmp/ckks_work") -> dict[str, str]:
    out_dir = Path("/tmp/ckks_out")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() if gpu_binary else "no GPU"
    backend = ["--backend", "heongpu", "--gpu-binary", str(_binary("ws5_gpu_verify"))] if gpu_binary else []
    cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", *backend, "--work-dir", work_dir,
           "--out-dir", str(out_dir), *args]
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                          env={**os.environ, "HF_HOME": "/hf", "PYTHONPATH": "/repo"})
    hf_cache.commit()
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {}
    files["modal_run.log"] = (f"$ {shlex.join(cmd)}\nnvidia-smi: {smi}\nexit={proc.returncode}\n--- stdout ---\n"
                              f"{proc.stdout[-20000:]}\n--- stderr ---\n{proc.stderr[-20000:]}")
    files["nvidia_smi"] = smi
    return files


@app.function(gpu="H100", cpu=8, memory=98304, timeout=3600, volumes={"/hf": hf_cache, "/fix": fixtures},
              secrets=[hf_secret])
def run_verify(args: str) -> dict[str, str]:
    fixtures.reload()
    return _verify(shlex.split(args), gpu_binary=True)


@app.function(cpu=8, memory=65536, timeout=3600, volumes={"/hf": hf_cache, "/fix": fixtures, "/mnt/fhe": ws2_runs},
              secrets=[hf_secret])
def run_export(args: str, work_dir: str = "/tmp/ckks_work") -> dict[str, str]:
    files = _verify(["--export-only", *shlex.split(args)], gpu_binary=False, work_dir=work_dir)
    fixtures.commit()
    return files


@app.function(cpu=8, memory=65536, timeout=3600, volumes={"/fix": fixtures})
def run_plaintext(args: str, noise: str = "") -> dict[str, str]:
    """ws5_gpu_verify built against the plaintext stand-in (gpu/plaintext) from the mounted source, on fixtures in the
    fixtures volume, through verify_ckks_blocks' receipt path. noise sets WS5_PLAINTEXT_NOISE (empty: exact)."""
    src = f"{_REMOTE_PKG}/ckks_verify/gpu"
    build = subprocess.run(["g++", "-O2", "-fopenmp", "-std=c++17", "-I", f"{src}/plaintext", "-I", _EXAMPLES,
                            f"{src}/ws5_gpu_verify.cpp", f"{src}/plaintext/ws5_jit.cpp", "-o", "/tmp/ws5_plaintext"],
                           capture_output=True, text=True)
    if build.returncode != 0:
        return {"modal_run.log": f"build failed\n{build.stderr[-6000:]}\nexit=1\n", "nvidia_smi": "no GPU"}
    out_dir = Path("/tmp/ckks_out")
    cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--backend", "heongpu", "--gpu-binary", "/tmp/ws5_plaintext",
           "--work-dir", "/tmp/ckks_work", "--out-dir", str(out_dir), *shlex.split(args)]
    env = {**os.environ, "PYTHONPATH": "/repo", **({"WS5_PLAINTEXT_NOISE": noise} if noise else {})}
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True, env=env)
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {}
    files["modal_run.log"] = (f"$ {shlex.join(cmd)}\nWS5_PLAINTEXT_NOISE={noise or '(exact)'}\nexit={proc.returncode}\n"
                              f"--- stdout ---\n{proc.stdout[-20000:]}\n--- stderr ---\n{proc.stderr[-20000:]}")
    files["nvidia_smi"] = "no GPU (plaintext stand-in)"
    return files


@app.local_entrypoint()
def plaintext(spec: str, noise: str = "", dest: str = "/tmp/ws5/plaintext") -> None:
    """Run ``spec`` (with --fixtures-from) through the plaintext stand-in on a CPU container: layouts and levels in exact
    arithmetic, or the CKKS noise model with --noise 1. Receipts go to ``dest``, outside the repo."""
    t0 = time.time()
    files = run_plaintext.remote(spec, noise)
    print(f"[ledger] plaintext {_tag(spec)}: cpu container {time.time() - t0:.0f} s")
    _save(files, Path(dest), "cpu (plaintext stand-in)")


@app.function(cpu=8, memory=65536, timeout=3600, volumes={"/hf": hf_cache}, secrets=[hf_secret])
def run_script(path: str, args: str) -> str:
    proc = subprocess.run(["python", f"{_REMOTE_PKG}/{path}", *shlex.split(args)], cwd="/repo", capture_output=True,
                          text=True, env={**os.environ, "HF_HOME": "/hf", "PYTHONPATH": "/repo"})
    return f"exit={proc.returncode}\n--- stdout ---\n{proc.stdout[-30000:]}\n--- stderr ---\n{proc.stderr[-6000:]}"


@app.local_entrypoint()
def script(path: str, args: str = "") -> None:
    """Run a script of this package (``path`` relative to competition/fhe_nemotron) on a CPU container with the HF
    cache, e.g. ckks_verify/gpu/chain_vs_student.py."""
    t0 = time.time()
    out = run_script.remote(path, args)
    print(f"[ledger] script {path}: cpu container {time.time() - t0:.0f} s")
    print(out)


@app.function(cpu=1, timeout=300)
def build_check() -> str:
    """The image build compiled ws5_gpu_verify (with ws5_jit.cu) against HEonGPU; this lists the binaries, so a compile
    check costs no GPU time."""
    return subprocess.run("find /heongpu/build -type f -name 'ws5_*' -perm -u+x -exec ls -la {} +", shell=True,
                          capture_output=True, text=True).stdout


@app.local_entrypoint()
def build() -> None:
    print(build_check.remote())


@app.function(cpu=4, memory=16384, timeout=1800)
def run_tests(target: str) -> str:
    proc = subprocess.run(["python", "-m", "unittest", "-v", target], cwd="/repo", capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": "/repo"})
    return f"exit={proc.returncode}\n{proc.stdout[-6000:]}\n{proc.stderr[-12000:]}"


def _save(files: dict[str, str], dest: Path, runner: str) -> None:
    smi = files.pop("nvidia_smi")
    named = [n for n in files if n.startswith(("receipt_", "export_"))]
    tag = named[0].split("_", 1)[1][:-len(".json")] if named else f"failed-{len(files)}"
    files[f"modal_{tag}.log"] = files.pop("modal_run.log")
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name.startswith("receipt_"):
            receipt = json.loads(text)
            receipt["host"]["runner"] = f"Modal container {runner} ({smi}), cpu=8"
            text = json.dumps(receipt, indent=2) + "\n"
        (dest / name).write_text(text)
        print(f"wrote {dest / name}")
    print(files[f"modal_{tag}.log"][-4000:])


def _tag(args: str) -> str:
    parts = shlex.split(args)
    if "--tag" not in parts:
        raise SystemExit(f"campaign runs need --tag: {args}")
    return parts[parts.index("--tag") + 1]


@app.local_entrypoint()
def campaign(runs: str, dest: str = str(_PKG / "results" / "ckks"), gpu: str = "H100") -> None:
    """Per run, in order and one container at a time: export the fixtures on a CPU container into the fixtures
    volume, then evaluate them on one GPU. Prints each container's wall time for the spend ledger."""
    specs = [run.strip() for run in runs.split(";") if run.strip()]
    for spec in specs:
        t0 = time.time()
        files = run_export.remote(spec, work_dir=f"/fix/{_tag(spec)}")
        print(f"[ledger] export {_tag(spec)}: cpu container {time.time() - t0:.0f} s")
        exported = "\nexit=0\n" in files["modal_run.log"]
        _save(files, Path(dest) / "exports", "cpu")
        if not exported:
            raise SystemExit(f"export {_tag(spec)} failed; no GPU run")
        fixture_dir = f"/fix/{_tag(spec)}/fixtures_{_tag(spec)}"
        t0 = time.time()
        result = run_verify.with_options(gpu=gpu).remote(f"{spec} --fixtures-from {fixture_dir}")
        print(f"[ledger] verify {_tag(spec)}: {gpu} container {time.time() - t0:.0f} s")
        _save(result, Path(dest), f"gpu={gpu}")


@app.local_entrypoint()
def export(runs: str, dest: str = str(_PKG / "results" / "ckks")) -> None:
    """The export half of ``campaign``: per ``;``-separated spec, one CPU container writes the fixtures to the fixtures
    volume under /fix/<tag>/fixtures_<tag>, for ``verify --spec "... --fixtures-from ..."``."""
    for spec in [run.strip() for run in runs.split(";") if run.strip()]:
        t0 = time.time()
        files = run_export.remote(spec, work_dir=f"/fix/{_tag(spec)}")
        print(f"[ledger] export {_tag(spec)}: cpu container {time.time() - t0:.0f} s")
        _save(files, Path(dest) / "exports", "cpu")
        if "\nexit=0\n" not in files[next(n for n in files if n.startswith("modal_"))]:
            raise SystemExit(f"export {_tag(spec)} failed")


@app.local_entrypoint()
def verify(spec: str, dest: str = str(_PKG / "results" / "ckks"), gpu: str = "H100") -> None:
    """Evaluate fixtures an earlier campaign exported (``spec`` names them with --fixtures-from) on one GPU, without
    exporting again."""
    if "--fixtures-from" not in shlex.split(spec):
        raise SystemExit("verify needs --fixtures-from <directory on the fixtures volume>")
    t0 = time.time()
    result = run_verify.with_options(gpu=gpu).remote(spec)
    print(f"[ledger] verify {_tag(spec)}: {gpu} container {time.time() - t0:.0f} s")
    _save(result, Path(dest), f"gpu={gpu}")


@app.local_entrypoint()
def export_check(args: str, dest: str = "/tmp/ws5/export_check") -> None:
    _save(run_export.remote(args), Path(dest), "cpu")


@app.local_entrypoint()
def tests(target: str = "competition.fhe_nemotron.tests.test_poly_ops") -> None:
    print(run_tests.remote(target))
