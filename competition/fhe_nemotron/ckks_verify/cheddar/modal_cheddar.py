"""Run ckks_verify's Nemotron circuits on Cheddar (scale-snu/cheddar-fhe, MIT, pinned commit) on one Modal H100.

    modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::bench
    modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::verify --spec "<verify_ckks_blocks args>" \
        [--variants "nohoist:CHEDDAR_HOIST=0;hoisted:CHEDDAR_HOIST=1"] [--gpus 4 --timeout 1200]
    modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::build_check

``bench`` times Cheddar's primitives and measures its bootstrap's precision (cheddar_bench.cpp), one process per
parameter file, and writes results/ckks/cheddar_primitives_h100.json. ``verify`` runs verify_ckks_blocks with the
HEonGPU verifier (gpu/ws5_gpu_verify.cpp) built against session/heongpu/heongpu.hpp, Cheddar under HEonGPU's session
API, on fixtures that gpu/modal_gpu.py exported to the ws5-ckks-fixtures volume (``spec`` names them with
--fixtures-from; the volume is mounted read-only). ``variants`` runs the spec once per variant, one after another in the
same container, each with its own environment and tag (an A/B on one GPU). ``gpus`` asks for a node with that many
H100s (``gpu="H100!:<n>"``: the ! stops Modal from filling the request with H200s, which it did once for H100:4); the
verifier spreads over them when the spec (--gpus) or a variant (WS5_GPUS) says so, and the container stops before any
work if its GPUs are not H100s.
Strictly one GPU container at a time: nothing here fans out.

Cheddar is built with cheddar/patches/multi_device.patch: its process-wide statics become per thread (one thread per
device) and UserInterface gains a constructor that takes another device's secret, so peer sessions share one key.
``build_check`` builds the image and lists the binaries on a CPU container, so compile errors cost no GPU time.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

import modal

CHEDDAR_COMMIT = "ddca3f3ce0032158dc9067d5a7f5ebb4f73adf4a"  # v1.1.0
JSON_HPP = "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent.parent
_REMOTE_PKG = "/repo/competition/fhe_nemotron"
PARAM_DIR = "/cheddar-params"
DEFAULT_PARAMS = "bootparam_40_l18_stc_first.json,bootparam_40_stc_first.json,bootparam_35_stc_first.json,bootparam_40.json"

# WS5_BASE_SOURCE: a ws5_gpu_verify.cpp from an earlier commit, built beside the current one as cheddar_verify_base
# (same session and Cheddar) for before/after runs in one container (``suite`` steps with "binary": "base").
BASE_SOURCE = os.environ.get("WS5_BASE_SOURCE", "")

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .apt_install("git", "build-essential", "libgmp-dev", "wget")
    .pip_install("cmake>=3.24,<4", "ninja", "numpy")
    .add_local_file(str(_HERE / "patches" / "multi_device.patch"), "/ws5patches/multi_device.patch", copy=True)
    .add_local_file(str(_HERE / "patches" / "overnight.patch"), "/ws5patches/overnight.patch", copy=True)
    .run_commands(
        "git clone https://github.com/scale-snu/cheddar-fhe.git /cheddar",
        f"cd /cheddar && git checkout {CHEDDAR_COMMIT}",
        "cd /cheddar && git apply /ws5patches/multi_device.patch && git apply /ws5patches/overnight.patch",
        "cd /cheddar && cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_CUDA_ARCHITECTURES=90 "
        "-D BUILD_UNITTEST=OFF && cmake --build build --target cheddar -j 16",
        f"mkdir -p /ws5json {PARAM_DIR} && wget -q {JSON_HPP} -O /ws5json/json.hpp && cp /cheddar/parameters/*.json {PARAM_DIR}/",
    )
    # verify_ckks_blocks imports the package, whose __init__ imports torch (as in gpu/modal_gpu.py).
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==5.26.0", "safetensors", "huggingface_hub")
    .add_local_dir(str(_HERE), "/cheddar/ws5/cheddar", copy=True, ignore=["**/__pycache__/**"])
    .add_local_file(str(_HERE.parent / "gpu" / "ws5_gpu_verify.cpp"), "/cheddar/ws5/gpu/ws5_gpu_verify.cpp", copy=True)
    .add_local_file(str(_HERE.parent / "gpu" / "ws5_jit.hpp"), "/cheddar/ws5/gpu/ws5_jit.hpp", copy=True)
)
if BASE_SOURCE:
    image = image.add_local_file(BASE_SOURCE, "/cheddar/ws5/base/ws5_gpu_verify.cpp", copy=True)
image = (
    image.run_commands(
        f"cp /cheddar/ws5/cheddar/params/*.json {PARAM_DIR}/",
        "echo 'add_subdirectory(ws5/cheddar)' >> /cheddar/CMakeLists.txt",
        "cd /cheddar && cmake -S . -B build -D WS5_JSON_DIR=/ws5json && "
        f"cmake --build build --target cheddar_bench overnight_bench cheddar_verify{' cheddar_verify_base' if BASE_SOURCE else ''} -j 16",
    )
    .add_local_dir(str(_PKG), _REMOTE_PKG, ignore=["results/**", "writeup/**", "eval_data_prereg/**", "**/__pycache__/**"])
)
fixtures = modal.Volume.from_name("ws5-ckks-fixtures").read_only()
# WS5_MODAL_APP names the app (its billing line), so runs of different work on this file stay apart.
app = modal.App(os.environ.get("WS5_MODAL_APP", "ws5-cheddar"), image=image)
# The next-token check reads token text from the fixtures' head.json; nothing here needs the Hub.
ENV = {"CHEDDAR_PARAM_DIR": PARAM_DIR, "HF_HUB_OFFLINE": "1"}


def _smi() -> str:
    """One GPU's name, driver and memory, with the count when the container has several."""
    lines = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip().splitlines()
    return f"{len(lines)}x {lines[0]}" if len(lines) > 1 else (lines[0] if lines else "no GPU")


@app.function(cpu=2, timeout=600)
def build_check() -> str:
    return subprocess.run("ls -la /cheddar/build/ws5/cheddar/ && nm -C /cheddar/build/libcheddar.a 2>/dev/null | "
                          "grep -c 'UserInterface.*UserInterface' || true", shell=True, capture_output=True,
                          text=True).stdout


@app.local_entrypoint()
def build() -> None:
    print(build_check.remote())


@app.function(gpu="H100", timeout=1800)
def run_bench(params: str, reps: int, boot_reps: int) -> dict:
    """cheddar_bench once per parameter file, each in its own process: Cheddar sets its constant memory (degree,
    alpha, L) once per process, so a second parameter set in the same process would run with the first one's."""
    presets, logs = [], []
    for name in [p for p in params.split(",") if p]:
        out = f"/tmp/bench_{name}"
        t0 = time.time()
        proc = subprocess.run(["/cheddar/build/ws5/cheddar/cheddar_bench", "--params", name, "--out", out,
                               "--reps", str(reps), "--boot-reps", str(boot_reps)],
                              capture_output=True, text=True, env={**os.environ, **ENV})
        logs.append(f"$ cheddar_bench --params {name} ({time.time() - t0:.0f} s) exit={proc.returncode}\n"
                    f"{proc.stderr[-6000:]}")
        if Path(out).exists():
            report = json.loads(Path(out).read_text())
            presets.extend(report["presets"])
        else:
            presets.append({"params": name, "error": f"exit {proc.returncode}, no report"})
    return {"presets": presets, "log": "\n".join(logs), "nvidia_smi": _smi()}


@app.local_entrypoint()
def bench(params: str = DEFAULT_PARAMS, reps: int = 20, boot_reps: int = 10,
          out: str = str(_PKG / "results" / "ckks" / "cheddar_primitives_h100.json")) -> None:
    t0 = time.time()
    r = run_bench.remote(params, reps, boot_reps)
    wall = time.time() - t0
    print(r["log"])
    print(f"[ledger] cheddar bench: H100 container {wall:.0f} s")
    report = {
        "library": "Cheddar",
        "cheddar_commit": CHEDDAR_COMMIT,
        "cuda_image": f"{CUDA_IMAGE}, CMAKE_CUDA_ARCHITECTURES=90",
        "runner": "Modal GPU container gpu=H100",
        "nvidia_smi": r["nvidia_smi"],
        "source": "competition/fhe_nemotron/ckks_verify/cheddar/cheddar_bench.cpp via cheddar/modal_cheddar.py::bench",
        "units": "milliseconds, medians of reps (bootstrap: boot_reps after 3 warm-ups); ops other than the bootstrap "
                 "on a ciphertext at the bootstrap's output level; errors are max |decrypted - expected| over 32768 "
                 "real slots",
        "reps": reps, "boot_reps": boot_reps,
        "container_wall_s": wall,
        "presets": r["presets"],
    }
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


@app.function(gpu="H100!", timeout=900)
def run_obench(params: str, reps: int, only: str = "") -> dict:
    """overnight_bench.cpp on one H100: bootstrap stages, real-only and sparse-slot bootstraps, batched encoding, the
    CtS split (``only`` picks parts by name)."""
    t0 = time.time()
    proc = subprocess.run(["/cheddar/build/ws5/cheddar/overnight_bench", "--params", params, "--out", "/tmp/obench.json",
                           "--reps", str(reps), *(["--only", only] if only else [])],
                          capture_output=True, text=True, env={**os.environ, **ENV})
    out = Path("/tmp/obench.json")
    return {"report": out.read_text() if out.exists() else "", "nvidia_smi": _smi(),
            "log": f"exit={proc.returncode} ({time.time() - t0:.0f} s)\n{proc.stderr[-12000:]}"}


@app.local_entrypoint()
def obench(params: str = "bootparam_40_l18_stc_first_h192.json", reps: int = 10, only: str = "",
           out: str = str(_PKG / "results" / "ckks" / "overnight_bench_h100.json")) -> None:
    t0 = time.time()
    r = run_obench.remote(params, reps, only)
    print(r["log"])
    print(f"[ledger] overnight bench: 1x H100 container {time.time() - t0:.0f} s")
    if r["report"]:
        report = json.loads(r["report"])
        report["nvidia_smi"] = r["nvidia_smi"]
        Path(out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")


def _variants(spec: str, variants: str) -> list[tuple[str, str, dict[str, str]]]:
    """(tag, spec, environment) per run: ``name:KEY=V,KEY=V`` entries separated by ``;``, each tagged <tag>-<name>;
    no variants is one run of ``spec`` as it is."""
    parts = shlex.split(spec)
    if "--fixtures-from" not in parts or "--tag" not in parts:
        raise SystemExit("verify needs --fixtures-from <directory on the fixtures volume> and --tag")
    i = parts.index("--tag") + 1
    if not variants:
        return [(parts[i], spec, {})]
    runs = []
    for v in [v.strip() for v in variants.split(";") if v.strip()]:
        name, _, assigns = v.partition(":")
        tag = f"{parts[i]}-{name}"
        env = dict(a.split("=", 1) for a in assigns.split(",") if a)
        runs.append((tag, shlex.join(parts[:i] + [tag] + parts[i + 1:]), env))
    return runs


def _runs(spec: str, variants: str) -> list[tuple[str, str, dict[str, str]]]:
    """_variants of each spec in ``spec`` (several separated by ' ;; ' run one after another in the container)."""
    return [run for one in spec.split(" ;; ") if one.strip() for run in _variants(one.strip(), variants)]


def _tail_progress(out_dir: Path, stop: threading.Event) -> None:
    """Print each verifier log's per-layer progress ([gpu] lines) and errors as they appear, so a stuck multi-GPU run
    shows in the ``modal run`` output and can be stopped before its timeout."""
    seen: dict[Path, int] = {}
    while not stop.wait(10):
        for path in out_dir.glob("verifier_*.log"):
            text = path.read_text(errors="replace")
            for line in text[seen.get(path, 0):].splitlines():
                if line.startswith(("[gpu]", "[setup]")) or "ERROR" in line or "error" in line:
                    print(f"[{path.stem}] {line}", flush=True)
            seen[path] = len(text)


@app.function(gpu="H100", cpu=8, memory=98304, timeout=3600, volumes={"/fix": fixtures})
def run_verify(spec: str, params: str, variants: str = "", expect_gpu: str = "") -> dict[str, str]:
    if expect_gpu and expect_gpu not in _smi():
        raise RuntimeError(f"asked for {expect_gpu} GPUs, got {_smi()}")
    out_dir = Path("/tmp/ckks_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_tail_progress, args=(out_dir, stop), daemon=True).start()
    logs = {}
    for tag, args, extra in _runs(spec, variants):
        cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--backend", "heongpu", "--gpu-binary",
               "/cheddar/build/ws5/cheddar/cheddar_verify", "--work-dir", "/tmp/ckks_work", "--out-dir", str(out_dir),
               *shlex.split(args)]
        env = {**os.environ, **ENV, "PYTHONPATH": "/repo", **({"CHEDDAR_PARAMS": params} if params else {}), **extra}
        t0 = time.time()
        proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True, env=env)
        logs[f"modal_{tag}.log"] = (
            f"$ {shlex.join(cmd)}\nCHEDDAR_PARAMS={params or '(preset default)'} {extra}\nexit={proc.returncode} "
            f"({time.time() - t0:.0f} s)\n--- stdout ---\n{proc.stdout[-20000:]}\n--- stderr ---\n{proc.stderr[-20000:]}")
    stop.set()
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {}
    files.update(logs)
    files["nvidia_smi"] = _smi()
    return files


@app.local_entrypoint()
def verify(spec: str, params: str = "", variants: str = "", dest: str = str(_PKG / "results" / "ckks"), gpus: int = 1,
           timeout: int = 3600) -> None:
    """One GPU container (``gpus`` H100s of one node) running verify_ckks_blocks on exported fixtures (``spec`` needs
    --fixtures-from and --tag), once per variant. ``timeout`` caps the container's seconds."""
    runs = _runs(spec, variants)
    fn = run_verify.with_options(gpu=f"H100!:{gpus}" if gpus > 1 else "H100!", cpu=2 * gpus + 8 if gpus > 1 else 8,
                                 timeout=timeout)
    t0 = time.time()
    files = fn.remote(spec, params, variants, "H100")
    print(f"[ledger] cheddar verify {', '.join(tag for tag, _, _ in runs)}: {gpus}x H100 container "
          f"{time.time() - t0:.0f} s")
    smi = files.pop("nvidia_smi")
    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name.startswith("receipt_"):
            receipt = json.loads(text)
            receipt["host"]["runner"] = (f"Modal container gpu=H100!{f':{gpus}' if gpus > 1 else ''} ({smi}), "
                                         f"cpu={2 * gpus + 8 if gpus > 1 else 8}")
            text = json.dumps(receipt, indent=2) + "\n"
        (dest_path / name).write_text(text)
        print(f"wrote {dest_path / name}")
    for tag, _, _ in runs:
        print(files[f"modal_{tag}.log"][-5000:])


BINARIES = {"current": "/cheddar/build/ws5/cheddar/cheddar_verify", "base": "/cheddar/build/ws5/cheddar/cheddar_verify_base"}
# ckks_verify/batched_modal.py::export_stack: user k's 42-layer P3 stack (user 0 in full, the others lane fixtures).
STACK_USERS = [f"/fix/b42-u{k}/fixtures_b42-u{k}" for k in range(8)]


def _watch(child: subprocess.Popen, log: Path, t0: float, timeout_s: float | None, first_layer_s: float | None) -> str:
    """Wait for child; stop its process group (and say why) past timeout_s, or past first_layer_s with no [gpu] line
    in its verifier log."""
    while child.poll() is None:
        elapsed = time.time() - t0
        why = ""
        if timeout_s and elapsed > timeout_s:
            why = "timed out"
        elif first_layer_s and elapsed > first_layer_s:
            text = log.read_text(errors="replace") if log.exists() else ""
            if "[gpu]" not in text:
                last = [l for l in text.splitlines() if l.startswith("[setup]")][-1:]
                why = f"setup watchdog: no layer after {first_layer_s:.0f} s (last: {last[0] if last else 'none'})"
        if why:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            return why
        time.sleep(5)
    return ""


@app.function(gpu="H100", cpu=8, memory=98304, timeout=3600, volumes={"/fix": fixtures})
def run_suite(steps: list[dict], params: str, expect_gpu: str = "") -> dict[str, str]:
    """Several runs one after another in this container, so they share its GPUs and host. A step is {"kind": "verify"
    (verify_ckks_blocks.py), "batched" (batched_verify.py) or "multitoken" (multitoken.py drive, its arguments with
    --fixtures-dir and --tag), "args": its arguments (with --tag), "binary": "current"
    or "base", "env": extra environment}; "batched" steps name users by count ("users": B takes STACK_USERS[:B]).
    "timeout_s" stops a step that runs longer, and "skip_after_s" skips a step that would start later than that into
    the container, so one slow step cannot cost the receipts of the others. "first_layer_s" is a setup watchdog: the
    step stops if its verifier log shows no layer ([gpu] line) that many seconds after it started."""
    if expect_gpu and expect_gpu not in _smi():
        raise RuntimeError(f"asked for {expect_gpu} GPUs, got {_smi()}")
    out_dir = Path("/tmp/ckks_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_tail_progress, args=(out_dir, stop), daemon=True).start()
    logs = {}
    start = time.time()
    for step in steps:
        binary = BINARIES[step.get("binary", "current")]
        args = shlex.split(step["args"])
        tag = args[args.index("--tag") + 1]
        if time.time() - start > step.get("skip_after_s", float("inf")):
            logs[f"modal_{tag}.log"] = f"skipped: {time.time() - start:.0f} s into the container"
            print(f"[suite] {tag}: skipped", flush=True)
            continue
        if step["kind"] == "verify":
            cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--backend", "heongpu", "--gpu-binary", binary,
                   "--work-dir", "/tmp/ckks_work", "--out-dir", str(out_dir), *args]
        elif step["kind"] == "multitoken":
            cmd = ["python", MT_SCRIPT, "drive", "--binary", binary, "--out-dir", str(out_dir), *args]
        else:
            cmd = ["python", f"{_REMOTE_PKG}/ckks_verify/batched_verify.py", "--gpu-binary", binary, "--work-dir",
                   "/tmp/ckks_work", "--out-dir", str(out_dir), *args,
                   *[a for d in STACK_USERS[:step["users"]] for a in ("--fixtures-from", d)]]
        env = {**os.environ, **ENV, "PYTHONPATH": "/repo", **({"CHEDDAR_PARAMS": params} if params else {}),
               **step.get("env", {})}
        t0 = time.time()
        # Its own process group, so a timeout also stops the verifier the wrapper started.
        child = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                                 start_new_session=True)
        # Drain the pipes on threads so the watchdog loop below never blocks the child.
        drained: dict[str, str] = {}
        drains = [threading.Thread(target=lambda k=k, f=f: drained.__setitem__(k, f.read()), daemon=True)
                  for k, f in (("out", child.stdout), ("err", child.stderr))]
        for d in drains:
            d.start()
        reason = _watch(child, out_dir / f"verifier_{tag}.log", t0, step.get("timeout_s"), step.get("first_layer_s"))
        child.wait()
        for d in drains:
            d.join()
        out, err = drained.get("out", ""), drained.get("err", "")
        if reason:
            err += f"\n{reason}"
        proc = subprocess.CompletedProcess(cmd, child.returncode, out, err)
        logs[f"modal_{tag}.log"] = (
            f"$ {shlex.join(cmd)}\nCHEDDAR_PARAMS={params or '(preset default)'} {step.get('env', {})}\n"
            f"exit={proc.returncode} ({time.time() - t0:.0f} s)\n--- stdout ---\n{proc.stdout[-20000:]}\n"
            f"--- stderr ---\n{proc.stderr[-20000:]}")
        print(f"[suite] {tag}: exit={proc.returncode} ({time.time() - t0:.0f} s)\n{proc.stdout[-1500:]}", flush=True)
    stop.set()
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()}
    files.update(logs)
    files["nvidia_smi"] = _smi()
    return files


@app.local_entrypoint()
def suite(plan: str, params: str = "bootparam_40_l18_stc_first_h192.json", dest: str = str(_PKG / "results" / "ckks"),
          logs: str = "/tmp/ws5turbo/gpu", gpus: int = 1, timeout: int = 3600, memory_gb: int = 96) -> None:
    """One container (``gpus`` H100s of one node) running the steps of ``plan`` (a JSON list, see run_suite) one after
    another. Receipts go to ``dest``, verifier logs to ``logs`` (outside the repo)."""
    steps = json.loads(Path(plan).read_text())
    fn = run_suite.with_options(gpu=f"H100!:{gpus}" if gpus > 1 else "H100!", cpu=2 * gpus + 8 if gpus > 1 else 8,
                                memory=memory_gb * 1024, timeout=timeout)
    t0 = time.time()
    files = fn.remote(steps, params, "H100")
    print(f"[ledger] cheddar suite {Path(plan).name}: {gpus}x H100 container {time.time() - t0:.0f} s")
    smi = files.pop("nvidia_smi")
    Path(dest).mkdir(parents=True, exist_ok=True)
    Path(logs).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name.startswith("receipt_"):
            receipt = json.loads(text)
            receipt.setdefault("host", {})["runner"] = (f"Modal container gpu=H100!{f':{gpus}' if gpus > 1 else ''} "
                                                        f"({smi}), cpu={2 * gpus + 8 if gpus > 1 else 8}")
            (Path(dest) / name).write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"wrote {Path(dest) / name}")
        else:
            (Path(logs) / name).write_text(text)
        if name.startswith("modal_"):
            print(f"--- {name}\n{text[-3000:]}")


BATCH_USERS = [f"/fix/batch-u{k}/fixtures_batch-u{k}" for k in range(8)]  # ckks_verify/batched_modal.py::export


@app.function(gpu="H100", cpu=8, memory=98304, timeout=3600, volumes={"/fix": fixtures})
def run_batched(lanes: str, modes: str, params: str, repeats: int) -> dict[str, str]:
    """ckks_verify/batched_verify.py for every B in ``lanes`` and every mode, one after another in this container: pre
    (setup pre-encodes the diagonals that fit past --reserve-gb, as the per-block receipts did) or jit (--cache-gb 0,
    every diagonal encoded just in time, as in the 42-layer run)."""
    out_dir = Path("/tmp/batched_out")
    files: dict[str, str] = {}
    for mode in [m for m in modes.split(",") if m]:
        for b in [int(v) for v in lanes.split(",") if v]:
            tag = f"cheddar_batched_b{b}" + ("" if mode == "pre" else f"_{mode}")
            cmd = ["python", f"{_REMOTE_PKG}/ckks_verify/batched_verify.py", "--gpu-binary",
                   "/cheddar/build/ws5/cheddar/cheddar_verify", "--lanes", str(b), "--work-dir", "/tmp/batched_work",
                   "--out-dir", str(out_dir), "--tag", tag, "--online-repeats", str(repeats),
                   *(["--cache-gb", "0"] if mode == "jit" else []),
                   *[a for d in BATCH_USERS[:b] for a in ("--fixtures-from", d)]]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  env={**os.environ, **ENV, **({"CHEDDAR_PARAMS": params} if params else {})})
            files[f"modal_{tag}.log"] = (f"$ {shlex.join(cmd)}\nexit={proc.returncode} ({time.time() - t0:.0f} s)\n"
                                         f"--- stdout ---\n{proc.stdout[-8000:]}\n--- stderr ---\n{proc.stderr[-8000:]}")
    files.update({p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir.exists() else {})
    files["nvidia_smi"] = _smi()
    return files


@app.local_entrypoint()
def batched(lanes: str = "1,2,4,8", modes: str = "pre,jit", params: str = "bootparam_40_l18_stc_first_h192.json",
            repeats: int = 3, dest: str = str(_PKG / "results" / "ckks"), logs: str = "/tmp/ws5_batch/gpu") -> None:
    """Batched-slot receipts (receipt_cheddar_batched_b<B>[_jit].json) on one H100 container; verifier logs go to
    ``logs``, outside the repo."""
    t0 = time.time()
    files = run_batched.remote(lanes, modes, params, repeats)
    print(f"[ledger] cheddar batched lanes {lanes} modes {modes}: H100 container {time.time() - t0:.0f} s")
    smi = files.pop("nvidia_smi")
    Path(dest).mkdir(parents=True, exist_ok=True)
    Path(logs).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name.startswith("receipt_"):
            receipt = json.loads(text)
            receipt["host"]["runner"] = f"Modal container gpu=H100 ({smi}), cpu=8"
            (Path(dest) / name).write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"wrote {Path(dest) / name}")
        else:
            (Path(logs) / name).write_text(text)
        if name.startswith("modal_"):
            print(f"--- {name}\n{text[-2500:]}")


# Multi-token generation (ckks_verify/multitoken.py): the prompt probe and the export on CPU containers with the HF
# cache, the plaintext stand-in's decode on a CPU container, then one decode on 8 H100s.
P3_CONFIG = "/cfg/final-p3-fhe-circuit-config.json"
D8_PARAMS = "bootparam_40_l18_stc_first_h192_d8.json"  # the 129.7-bit chain
MT_SCRIPT = f"{_REMOTE_PKG}/ckks_verify/multitoken.py"
mt_image = image.add_local_file(str(_PKG / "results/final/p3/p3-fhe-circuit-config.json"), P3_CONFIG)
hf_cache = modal.Volume.from_name("ws5-ckks-hf-cache")
fixtures_rw = modal.Volume.from_name("ws5-ckks-fixtures")
# With HF_TOKEN in the launching shell the CPU stages may download a revision the hf-cache volume lacks; without it they
# stay offline on that volume.
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {})


def _hub_env() -> dict[str, str]:
    return {**ENV, "HF_HOME": "/hf", "PYTHONPATH": "/repo", "OMP_NUM_THREADS": "16",
            **({"HF_HUB_OFFLINE": "0"} if os.environ.get("HF_TOKEN") else {})}


def _mt_run(cmd: list[str], env: dict[str, str], out_dir: Path | None = None) -> dict[str, str]:
    t0 = time.time()
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True, env={**os.environ, **env})
    files = {p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()} if out_dir and out_dir.exists() else {}
    files["modal_multitoken.log"] = (f"$ {shlex.join(cmd)}\nexit={proc.returncode} ({time.time() - t0:.0f} s)\n"
                                     f"--- stdout ---\n{proc.stdout[-30000:]}\n--- stderr ---\n{proc.stderr[-12000:]}")
    return files


@app.function(image=mt_image, cpu=16, memory=98304, timeout=5400, volumes={"/hf": hf_cache, "/fix": fixtures_rw},
              secrets=[hf_secret])
def run_mt_cpu(stage: str, args: str) -> dict[str, str]:
    """multitoken.py probe or export (the checkpoint from the HF cache volume, fixtures to the fixtures volume)."""
    files = _mt_run(["python", MT_SCRIPT, stage, *shlex.split(args)], _hub_env())
    fixtures_rw.commit()
    return files


@app.function(image=mt_image, cpu=16, memory=65536, timeout=7200, volumes={"/hf": hf_cache, "/fix": fixtures_rw},
              secrets=[hf_secret])
def run_mt_plan(plan: list[dict]) -> dict[str, str]:
    """multitoken.py stages one after another in one CPU container (one model download, one container): each step is
    {"stage": probe | calibrate | export | fetch | select, "args": its arguments, "timeout_s": seconds}, or
    {"script": a script of the package (e.g. verify_ckks_blocks.py for --export-only), "args": ...}. select picks the
    first --candidates entry whose probe line (from the step before) meets the demo's rule (P3's greedy answer ends
    with <|im_end|>, has --min..--max tokens and contains the expected answer) and exports it with --export-args. Files
    named in a step's "collect" come back."""
    env = {**os.environ, **_hub_env()}
    logs, files, probe_out = [], {}, ""
    for step in plan:
        t0 = time.time()
        if "script" in step:
            cmd = ["python", f"{_REMOTE_PKG}/{step['script']}", *shlex.split(step["args"])]
        elif step["stage"] == "select":
            sel = json.loads(step["args"])
            lines = [json.loads(line) for line in probe_out.splitlines() if line.startswith("{\"prompt\"")]
            chosen = None
            for cand in sel["candidates"]:
                hit = next((p for p in lines if p["prompt"] == cand["prompt"]), None)
                ok = hit and hit["p3_ends"] and sel["min"] <= hit["p3_tokens"] <= sel["max"] and cand["answer"] in hit["p3"]
                logs.append(f"[select] {cand['prompt'][:60]!r}: {'chosen' if ok and not chosen else ('meets' if ok else 'no')}"
                            f" ({hit and hit['p3_tokens']} tokens, P3 {hit and hit['p3']!r})")
                if ok and not chosen:
                    chosen = cand
            files["selected.json"] = json.dumps({"chosen": chosen, "rule": {k: sel[k] for k in ("min", "max")}}, indent=1)
            if not chosen:
                logs.append("[select] no candidate meets the rule; stopping")
                break
            cmd = ["python", MT_SCRIPT, "export", "--prompt", chosen["prompt"], *shlex.split(sel["export_args"])]
        else:
            cmd = ["python", MT_SCRIPT, step["stage"], *shlex.split(step["args"])]
        try:
            proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True, env=env,
                                  timeout=step.get("timeout_s"))
            out, err, code = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            err, code = f"timed out after {step.get('timeout_s')} s", -1
        if step.get("stage") == "probe":
            probe_out = out
        logs.append(f"$ {shlex.join(cmd)}\nexit={code} ({time.time() - t0:.0f} s)\n--- stdout ---\n{out[-12000:]}\n"
                    f"--- stderr ---\n{err[-6000:]}")
        for path in step.get("collect", []):
            if Path(path).exists():
                files[Path(path).name] = Path(path).read_text()
        fixtures_rw.commit()
        if code != 0:
            break
    files["modal_multitoken.log"] = "\n".join(logs)
    return files


def _build_plaintext() -> str:
    src = f"{_REMOTE_PKG}/ckks_verify/gpu"
    build = subprocess.run(["g++", "-O2", "-fopenmp", "-std=c++17", "-I", f"{src}/plaintext", "-I", "/ws5json",
                            f"{src}/ws5_gpu_verify.cpp", f"{src}/plaintext/ws5_jit.cpp", "-o", "/tmp/ws5_plaintext"],
                           capture_output=True, text=True)
    return "" if build.returncode == 0 else build.stderr[-6000:]


@app.function(image=mt_image, cpu=16, memory=65536, timeout=3600, volumes={"/fix": fixtures})
def run_standin_ab(records: str, variants: str) -> dict[str, str]:
    """One 42-layer single-token stack through the plaintext stand-in (exact arithmetic) per variant (name:flags;...),
    then every layer's output against the first variant's: --op-sync and --drop-early must not change a value."""
    import numpy as np  # noqa: PLC0415

    err = _build_plaintext()
    if err:
        return {"standin_ab.json": json.dumps({"build_error": err})}
    fx = [r["fixture"] for r in json.loads(Path(records).read_text())]
    fx = [f if Path(f).exists() else str(Path(records).parent / Path(f).name) for f in fx]
    runs, logs = [], []
    for v in [v for v in variants.split(";") if v.strip()]:
        name, _, flags = v.partition(":")
        out = Path(f"/tmp/ab_{name}")
        out.mkdir(parents=True, exist_ok=True)
        cmd = ["/tmp/ws5_plaintext", "--mode", "stack", "--fixtures", ",".join(fx), "--out", str(out / "report.json"),
               "--decrypted-dir", str(out), "--preset", "slim", "--correct-sites", "gated,cubic", "--cache-gb", "0",
               *shlex.split(flags)]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "16"})
        logs.append(f"$ {shlex.join(cmd)}\nexit={proc.returncode} ({time.time() - t0:.0f} s)\n{proc.stderr[-3000:]}")
        report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
        layers = report["runs"][0].get("online", {}).get("layers", []) if report.get("runs") else []
        runs.append({"name": name, "flags": flags, "exit": proc.returncode, "dir": out, "wall_s": time.time() - t0,
                     "levels": [{"block": layer.get("block_name"), "min_levels_left": layer.get("min_levels_left"),
                                 "output_levels_left": layer.get("output_levels_left"),
                                 "refreshes": [(x["site"].split(":")[-1], x["levels_left_before"])
                                               for x in layer.get("refreshes", [])]}
                                for layer in layers]})
    base = runs[0]
    for r in runs[1:]:
        diffs = []
        for a in sorted(base["dir"].glob("*.f64")):
            b = r["dir"] / a.name
            if b.exists():
                x, y = np.fromfile(a, "<f8"), np.fromfile(b, "<f8")
                diffs.append({"file": a.name, "max_abs_diff": float(np.max(np.abs(x - y))),
                              "rel_l2_diff": float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-300))})
        r["vs_" + base["name"]] = {"layers": len(diffs), "max_abs_diff": max((d["max_abs_diff"] for d in diffs), default=None),
                                   "max_rel_l2_diff": max((d["rel_l2_diff"] for d in diffs), default=None),
                                   "per_layer": diffs}
    for r in runs:
        r["dir"] = str(r["dir"])
    return {"standin_ab.json": json.dumps(runs, indent=1), "standin_ab.log": "\n".join(logs)}


@app.function(image=mt_image, cpu=16, memory=65536, timeout=7200, volumes={"/fix": fixtures})
def run_mt_plaintext(fixtures_dir: str, steps: int, noise: str = "") -> dict[str, str]:
    """The decode through ws5_gpu_verify built against the plaintext stand-in (exact arithmetic, or the CKKS noise model
    with noise), then step 0 against the stand-in's single-token stack run on the same fixtures (the path every earlier
    receipt took): the decode mode must not change a single-token pass."""
    err = _build_plaintext()
    if err:
        return {"modal_multitoken.log": f"build failed\n{err}"}
    out = Path("/tmp/mt_out")
    env = {"PYTHONPATH": "/repo", "OMP_NUM_THREADS": "16", **({"WS5_PLAINTEXT_NOISE": noise} if noise else {})}
    tag = "plaintext_multitoken" + ("_noise" if noise else "")
    files = _mt_run(["python", MT_SCRIPT, "drive", "--binary", "/tmp/ws5_plaintext", "--fixtures-dir", fixtures_dir,
                     "--out-dir", str(out), "--tag", tag, "--steps", str(steps)], env, out)
    if noise:
        return files
    traj = json.loads((Path(fixtures_dir) / "trajectory.json").read_text())
    single = Path("/tmp/mt_single")
    cmd = ["/tmp/ws5_plaintext", "--mode", "stack", "--fixtures", ",".join(traj["fixtures"]), "--out",
           str(single / "report.json"), "--decrypted-dir", str(single), "--preset", "slim", "--correct-sites",
           "gated,cubic", "--cache-gb", "0"]
    single.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **env})
    import numpy as np  # noqa: PLC0415

    last = Path(traj["fixtures"][-1]).stem
    a = np.fromfile(single / f"stack_{last}.output.f64", dtype="<f8") if proc.returncode == 0 else None
    b = np.fromfile(out / f"decode_{tag}" / "step00.output.f64", dtype="<f8")
    files["single_token_check.json"] = json.dumps({
        "single_token_command": cmd, "exit": proc.returncode,
        "decode_step0_vs_single_token_max_abs": None if a is None else float(np.max(np.abs(a - b))),
        "decode_step0_vs_single_token_rel_l2": None if a is None else float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        "stderr_tail": proc.stderr[-3000:]}, indent=1)
    return files


@app.function(image=mt_image, gpu="H100!:8", cpu=24, memory=98304, timeout=540, volumes={"/fix": fixtures})
def run_mt_gpu(fixtures_dir: str, steps: int, tag: str, verifier_args: str, gpus: int = 8,
               timeout_s: float = 0, first_layer_s: float = 0) -> dict[str, str]:
    """The decode on ``gpus`` H100s on the 129.7-bit chain; stops before any work unless the node has them. The
    drive is stopped (and its logs still returned) past ``timeout_s``, or past ``first_layer_s`` with no [gpu] line."""
    smi = _smi()
    if (gpus > 1 and not smi.startswith(f"{gpus}x ")) or "H100" not in smi:
        raise RuntimeError(f"asked for {gpus} H100s, got {smi}")
    out = Path("/tmp/mt_out")
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_tail_progress, args=(out, stop), daemon=True).start()
    cmd = ["python", MT_SCRIPT, "drive", "--binary", BINARIES["current"], "--fixtures-dir", fixtures_dir,
           "--out-dir", str(out), "--tag", tag, "--steps", str(steps), "--gpus", str(gpus),
           "--verifier-args", verifier_args]
    t0 = time.time()
    stdout, stderr = Path("/tmp/mt_drive.stdout"), Path("/tmp/mt_drive.stderr")
    with stdout.open("w") as so, stderr.open("w") as se:
        # Its own process group, so the watchdog also stops the verifier the drive started.
        child = subprocess.Popen(cmd, cwd="/repo", stdout=so, stderr=se, start_new_session=True,
                                 env={**os.environ, **ENV, "PYTHONPATH": "/repo", "CHEDDAR_PARAMS": D8_PARAMS})
        reason = _watch(child, out / f"verifier_{tag}.log", t0, timeout_s or None, first_layer_s or None)
    stop.set()
    files = {p.name: p.read_text(errors="replace") for p in out.glob("*") if p.is_file()}
    files["modal_multitoken.log"] = (f"$ {shlex.join(cmd)}\nexit={child.returncode} ({time.time() - t0:.0f} s)"
                                     f"{f' STOPPED: {reason}' if reason else ''}\n--- stdout ---\n"
                                     f"{stdout.read_text(errors='replace')[-60000:]}\n--- stderr ---\n"
                                     f"{stderr.read_text(errors='replace')[-12000:]}")
    files["nvidia_smi"] = smi
    return files


@app.local_entrypoint()
def multitoken(stage: str, args: str = "", fixtures_dir: str = "", steps: int = 24, noise: str = "",
               tag: str = "cheddar_multitoken_8xh100_d8", verifier_args: str = "--primary-giants 0",
               dest: str = str(_PKG / "results" / "ckks"), logs: str = "/tmp/ws5mt/logs", gpus: int = 8,
               timeout: int = 540, first_layer_s: int = 480) -> None:
    """stage: probe, export or calibrate (``args`` for multitoken.py), plan (``args``: a JSON file of run_mt_plan
    steps), standin_ab (``args``: "<records.json> <name:flags;...>"), plaintext (the stand-in's decode on
    ``fixtures_dir``; ``steps`` 0: the reference chain's length), or gpu (the decode on ``gpus`` H100s within
    ``timeout`` seconds; the drive stops 60 s before it, or after ``first_layer_s`` with no layer done, so its logs
    still come back). Receipts of the gpu stage go to ``dest``, everything else to
    ``logs``."""
    t0 = time.time()
    if stage in ("probe", "export", "calibrate"):
        files = run_mt_cpu.remote(stage, args)
    elif stage == "plan":
        files = run_mt_plan.remote(json.loads(Path(args).read_text()))
    elif stage == "standin_ab":
        records, _, variants = args.partition(" ")
        files = run_standin_ab.remote(records, variants)
    elif stage == "plaintext":
        files = run_mt_plaintext.remote(fixtures_dir, steps, noise)
    elif stage == "gpu":
        fn = run_mt_gpu.with_options(gpu=f"H100!:{gpus}" if gpus > 1 else "H100!", cpu=24 if gpus > 1 else 8,
                                     timeout=timeout)
        files = fn.remote(fixtures_dir, steps, tag, verifier_args, gpus, max(timeout - 60, 60), first_layer_s)
    else:
        raise SystemExit("stage is probe, export, calibrate, plan, standin_ab, plaintext or gpu")
    print(f"[ledger] multitoken {stage}: {f'{gpus}x H100' if stage == 'gpu' else 'cpu'} container "
          f"{time.time() - t0:.0f} s")
    smi = files.pop("nvidia_smi", "no GPU")
    Path(logs).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name.startswith("receipt_") and stage == "gpu":
            receipt = json.loads(text)
            receipt["host"]["runner"] = f"Modal container gpu=H100!:{gpus} ({smi}), cpu={24 if gpus > 1 else 8}"
            (Path(dest) / name).write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"wrote {Path(dest) / name}")
        else:
            (Path(logs) / name).write_text(text)
    print(files.get("modal_multitoken.log", files.get("standin_ab.log", ""))[-8000:])
