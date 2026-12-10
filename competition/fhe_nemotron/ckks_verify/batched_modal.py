"""CPU side of the batched-slot runs (ckks_verify/batched_verify.py) on Modal: per-user fixtures and the plaintext check.

    modal run competition/fhe_nemotron/ckks_verify/batched_modal.py::export [--users 0,1,...,7]
    modal run competition/fhe_nemotron/ckks_verify/batched_modal.py::plaintext --lanes 1,2,4,8 [--noise 1]

``export`` writes one fixture set per user to the ws5-ckks-fixtures volume (/fix/batch-u<k>/fixtures_batch-u<k>):
layers 0 (Mamba), 1 (MLP) and 12 (staged decode attention) of the submitted weights under the P3 circuit, each from
that user's own prompt (PROMPTS[k], its first PROMPT_TOKENS tokens, so every user's attention row has the same
context), one CPU container per user, one after another. ``plaintext`` builds ws5_gpu_verify against the plaintext
stand-in (gpu/plaintext) and runs batched_verify for each B on those fixtures: the batch layouts in exact arithmetic,
or under the stand-in's CKKS noise model with --noise 1. The GPU runs are modal_cheddar.py::batched.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

JSON_HPP = "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent
_REMOTE_PKG = "/repo/competition/fhe_nemotron"
P3_CONFIG = "/cfg/final-p3-fhe-circuit-config.json"
MODEL = "mbdalpha/nemotron-3-nano-4b-fhe"
REVISION = "028bf61efe95ac2543b7d01eaa7e7c9d4381da48"
PROMPT_TOKENS = 26
# User 0 is export_ckks_blocks.DEFAULT_PROMPT (26 tokens), the prompt of every earlier receipt.
PROMPTS = [
    "The White Circle Halo competition asks whether a small hybrid language model can answer "
    "safety questions while every layer runs under homomorphic encryption.",
    "Homomorphic encryption lets a server compute on data it cannot read, so a hospital could ask a language model "
    "about a patient record without revealing a single field of it.",
    "Write a short poem about the ocean at night, the sound of waves on dark sand, and a lighthouse that keeps turning "
    "long after the last ship has passed.",
    "Explain step by step how to compute the derivative of x squared times the sine of x, and check the result by "
    "differentiating it again numerically.",
    "The quarterly report shows revenue grew eleven percent while operating costs fell, but the board still wants a "
    "plan to reduce customer churn before summer.",
    "Translate into French: The train to Lyon leaves at seven in the morning, so please pack the bags tonight and set "
    "two alarms before you go to sleep.",
    "Mamba layers keep a fixed size recurrent state, which is why a hybrid model can read a very long document without "
    "its memory growing with every token.",
    "Is it safe to mix bleach and vinegar when cleaning a bathroom? Answer carefully, explain the chemistry involved, "
    "and suggest a safer alternative cleaner.",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "wget", "git")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==5.26.0", "safetensors", "numpy", "huggingface_hub")
    .run_commands(f"mkdir -p /ws5json && wget -q {JSON_HPP} -O /ws5json/json.hpp")
    .add_local_file(str(_PKG / "results/final/p3/p3-fhe-circuit-config.json"), P3_CONFIG)
    .add_local_dir(str(_PKG), _REMOTE_PKG, ignore=["results/**", "writeup/**", "eval_data_prereg/**", "**/__pycache__/**"])
)
hf_cache = modal.Volume.from_name("ws5-ckks-hf-cache")
fixtures = modal.Volume.from_name("ws5-ckks-fixtures")
app = modal.App(os.environ.get("WS5_MODAL_APP", "ws5-batch"), image=image)


def user_dir(k: int) -> str:
    return f"/fix/batch-u{k}/fixtures_batch-u{k}"


@app.function(cpu=8, memory=65536, timeout=3600, volumes={"/hf": hf_cache, "/fix": fixtures})
def run_export(k: int) -> str:
    tag = f"batch-u{k}"
    cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--export-only", "--work-dir", f"/fix/{tag}",
           "--out-dir", "/tmp/out", "--tag", tag, "--layers", "0,1,12", "--attn-decode", "--compact-weights",
           "--model", MODEL, "--revision", REVISION, "--fhe-config", P3_CONFIG, "--prompt", PROMPTS[k],
           "--prompt-tokens", str(PROMPT_TOKENS)]
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                          env={**os.environ, "HF_HOME": "/hf", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/repo"})
    fixtures.commit()
    return f"user {k} exit={proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


@app.local_entrypoint()
def export(users: str = "0,1,2,3,4,5,6,7") -> None:
    for k in [int(u) for u in users.split(",") if u]:
        t0 = time.time()
        out = run_export.remote(k)
        print(f"[ledger] export user {k}: cpu container {time.time() - t0:.0f} s")
        print(out[-1500:])
        if "exit=0" not in out.splitlines()[0]:
            raise SystemExit(f"export of user {k} failed")


# The 42-layer stack for the combined batch x multi-GPU run (modal_cheddar.py::batched42): user 0's full fixtures under
# STACK_DIR(0), every other user's per-user tensors only (lane fixtures, see strip_lane) under STACK_DIR(k).
STACK_LAYERS = ",".join(str(i) for i in range(42))
LANE_TENSORS = {"input", "expected_output", "expected_ssm_state", "conv_state", "ssm_state", "k_cache", "v_cache",
                "hidden", "logits"}
DTYPE_BYTES = {"f64": 8, "f32": 4, "bf16": 2}


def stack_dir(k: int) -> str:
    return f"/fix/b42-u{k}/fixtures_b42-u{k}"


def strip_lane(user0: Path, src: Path, dst: Path) -> dict[str, int]:
    """Writes user k's fixtures (src) to dst with only the tensors that depend on the prompt (LANE_TENSORS), after
    checking that every other tensor (the weights) is byte-identical to user 0's: a batch's lanes share user 0's
    weights, so the verifier reads only these from a lane fixture (harmonize_batch)."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    dst.mkdir(parents=True, exist_ok=True)
    checked = kept = 0
    records = json.loads((src / "records.json").read_text())
    for r in records:
        r["fixture"] = str(dst / Path(r["fixture"]).name)
    (dst / "records.json").write_text(json.dumps(records, indent=1))
    for meta_path in sorted(src.glob("*.json")):
        if meta_path.name == "records.json":
            continue
        meta = json.loads(meta_path.read_text())
        ref = json.loads((user0 / meta_path.name).read_text())
        out = bytearray()
        tensors = {}
        with (src / meta["weights_file"]).open("rb") as fs, (user0 / ref["weights_file"]).open("rb") as fr:
            for name, t in meta["tensors"].items():
                size = t["length"] * DTYPE_BYTES[t.get("dtype", "f64")]
                fs.seek(t["offset_bytes"])
                data = fs.read(size)
                if name in LANE_TENSORS:
                    tensors[name] = {**t, "offset_bytes": len(out)}
                    out += data
                    kept += 1
                    continue
                r = ref["tensors"][name]
                if r["length"] != t["length"] or r.get("dtype", "f64") != t.get("dtype", "f64"):
                    raise ValueError(f"{meta_path.name}: {name} differs in shape or dtype from user 0's")
                fr.seek(r["offset_bytes"])
                if fr.read(size) != data:
                    raise ValueError(f"{meta_path.name}: {name} differs from user 0's")
                checked += 1
        meta["tensors"] = tensors
        meta["weights_sha256"] = hashlib.sha256(out).hexdigest()
        (dst / meta["weights_file"]).write_bytes(bytes(out))
        (dst / meta_path.name).write_text(json.dumps(meta))
    return {"weight_tensors_equal_to_user0": checked, "lane_tensors_kept": kept}


@app.function(cpu=8, memory=65536, timeout=7200, volumes={"/hf": hf_cache, "/fix": fixtures})
def run_export_stack(users: list[int]) -> str:
    """The 42-layer P3 stack (attention as decode rows, the circuit's student as context, compact weights) for each
    user, one after another: user 0 in full to the volume, the others exported to local disk and stripped."""
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    logs = []
    for k in users:
        tag = f"b42-u{k}"
        work = Path(f"/fix/{tag}") if k == 0 else Path(f"/tmp/{tag}")
        cmd = ["python", f"{_REMOTE_PKG}/verify_ckks_blocks.py", "--export-only", "--work-dir", str(work),
               "--out-dir", "/tmp/out", "--tag", tag, "--layers", STACK_LAYERS, "--stack", "--attn-decode",
               "--compact-weights", "--student-context", "--model", MODEL, "--revision", REVISION, "--fhe-config",
               P3_CONFIG, "--prompt", PROMPTS[k], "--prompt-tokens", str(PROMPT_TOKENS)]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                              env={**os.environ, "HF_HOME": "/hf", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/repo"})
        line = f"user {k} exit={proc.returncode} ({time.time() - t0:.0f} s)"
        if proc.returncode != 0:
            logs.append(f"{line}\n{proc.stdout[-3000:]}\n{proc.stderr[-5000:]}")
            break
        if k > 0:
            stats = strip_lane(Path(stack_dir(0)), work / f"fixtures_{tag}", Path(stack_dir(k)))
            (Path(f"/fix/{tag}") / "lane.json").write_text(json.dumps({"user": k, "prompt": PROMPTS[k], **stats}))
            shutil.rmtree(work)
            line += f" {stats}"
        fixtures.commit()
        logs.append(line)
        print(line, flush=True)
    return "\n".join(logs)


@app.local_entrypoint()
def export_stack(users: str = "0,1,2,3,4,5,6,7") -> None:
    t0 = time.time()
    out = run_export_stack.remote([int(u) for u in users.split(",") if u])
    print(f"[ledger] export 42-layer stack users {users}: cpu container {time.time() - t0:.0f} s")
    print(out[-6000:])


@app.function(cpu=8, memory=65536, timeout=3600, volumes={"/fix": fixtures})
def run_plaintext(lanes: str, noise: str, blocks: str) -> dict[str, str]:
    src = f"{_REMOTE_PKG}/ckks_verify/gpu"
    build = subprocess.run(["g++", "-O2", "-fopenmp", "-std=c++17", "-I", f"{src}/plaintext", "-I", "/ws5json",
                            f"{src}/ws5_gpu_verify.cpp", f"{src}/plaintext/ws5_jit.cpp", "-o", "/tmp/ws5_plaintext"],
                           capture_output=True, text=True)
    if build.returncode != 0:
        return {"build.log": build.stderr[-12000:]}
    files: dict[str, str] = {}
    out_dir = Path("/tmp/out")
    for b in [int(v) for v in lanes.split(",") if v]:
        tag = f"plaintext_b{b}{'_noise' if noise else ''}"
        cmd = ["python", f"{_REMOTE_PKG}/ckks_verify/batched_verify.py", "--gpu-binary", "/tmp/ws5_plaintext",
               "--lanes", str(b), "--work-dir", "/tmp/work", "--out-dir", str(out_dir), "--tag", tag,
               "--online-repeats", "1", "--cache-gb", "0", *(["--blocks", blocks] if blocks else []),
               *[a for k in range(b) for a in ("--fixtures-from", user_dir(k))]]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env={**os.environ, **({"WS5_PLAINTEXT_NOISE": noise} if noise else {})})
        files[f"run_{tag}.log"] = (f"exit={proc.returncode} ({time.time() - t0:.0f} s)\n{proc.stdout[-6000:]}\n"
                                   f"{proc.stderr[-8000:]}")
    files.update({p.name: p.read_text() for p in out_dir.glob("*") if p.is_file()})
    return files


@app.local_entrypoint()
def plaintext(lanes: str = "1,2,4,8", noise: str = "", blocks: str = "", dest: str = "/tmp/ws5_batch/plaintext") -> None:
    t0 = time.time()
    files = run_plaintext.remote(lanes, noise, blocks)
    print(f"[ledger] plaintext lanes {lanes}: cpu container {time.time() - t0:.0f} s")
    Path(dest).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (Path(dest) / name).write_text(text)
        if name.endswith(".log") and (name.startswith("run_") or name == "build.log"):
            print(f"--- {name}\n{text[-3000:]}")
