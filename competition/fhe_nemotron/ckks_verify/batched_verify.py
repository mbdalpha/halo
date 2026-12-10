"""Evaluate Nemotron blocks on CKKS ciphertexts that each hold a batch of B users, and check every user's lane.

    python competition/fhe_nemotron/ckks_verify/batched_verify.py --gpu-binary BIN --lanes 8 \
        --fixtures-from /fix/batch-u0/fixtures_batch-u0 --fixtures-from /fix/batch-u1/fixtures_batch-u1 ... \
        --work-dir /tmp/batch --out-dir /tmp/out --tag cheddar_batched_b8 \
        [--boot-preset slim --correct-sites gated,cubic --online-repeats 3 --cache-gb G]

Each --fixtures-from directory is one user: the same layers, exported from that user's own prompt
(verify_ckks_blocks.py --export-only --prompt ... --prompt-tokens N), so its inputs, carried states and PyTorch
references are that user's. The first B directories run. ws5_gpu_verify (--lanes B) packs the users into one
ciphertext per block input (user u's slot v at physical slot v * B + u), evaluates each block once per batch, and
decrypts every user's lane; this script compares each lane with that user's PyTorch student output (and new and
refreshed SSM state), so a value that leaked between users fails its lane. With B = 1 it runs the unbatched circuit on
user 0. It needs only numpy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_tensor(fixture: dict[str, Any], bin_path: Path, name: str) -> np.ndarray:
    ref = fixture["tensors"][name]
    dtype = ref.get("dtype", "f64")
    raw = np.fromfile(bin_path, dtype={"f64": "<f8", "f32": "<f4", "bf16": "<u2"}[dtype], count=ref["length"],
                      offset=ref["offset_bytes"])
    data = (raw.astype(np.uint32) << 16).view(np.float32) if dtype == "bf16" else raw
    return data.reshape(-1).astype(np.float64)


def errors(observed: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    diff = observed - expected
    ref_norm = float(np.linalg.norm(expected))
    return {
        "max_abs_error": float(np.max(np.abs(diff))),
        "relative_l2_error": float(np.linalg.norm(diff)) / ref_norm if ref_norm > 0 else float("nan"),
        "ref_max_abs": float(np.max(np.abs(expected))),
        "num_values": int(expected.size),
    }


def passed(e: dict[str, float] | None, tol: float) -> bool:
    """The verifier's rule: max abs error or relative L2 error below tol."""
    return e is None or e["max_abs_error"] < tol or e["relative_l2_error"] < tol


def lane_errors(fixture_path: Path, decrypted: Path, stem: str, tol: float) -> dict[str, Any]:
    """One user's errors for one block: its output and (Mamba) its new and refreshed SSM state."""
    fixture = json.loads(fixture_path.read_text())
    bin_path = fixture_path.with_name(fixture["weights_file"])
    out = {"output": errors(np.fromfile(decrypted / f"{stem}.output.f64", dtype="<f8"),
                            _load_tensor(fixture, bin_path, "expected_output"))}
    if "expected_ssm_state" in fixture["tensors"]:
        want = _load_tensor(fixture, bin_path, "expected_ssm_state")
        out["ssm_state"] = errors(np.fromfile(decrypted / f"{stem}.ssm_state.f64", dtype="<f8"), want)
        refreshed = decrypted / f"{stem}.ssm_state_refreshed.f64"
        if refreshed.exists():
            out["ssm_state_refreshed"] = errors(np.fromfile(refreshed, dtype="<f8"), want)
    out["passed"] = all(passed(e, tol) for k, e in out.items() if k != "passed")
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes())
    h.update(path.with_name(json.loads(path.read_text())["weights_file"]).read_bytes())
    return h.hexdigest()


def _git() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain", "--", "."))}


def block_entry(run: dict[str, Any], users: list[list[dict[str, Any]]], index: int, lanes: int, decrypted: Path,
                tol: float) -> dict[str, Any]:
    layer = run["online"]["layers"][0]
    name = layer["block_name"]
    per_lane = []
    for u in range(lanes):
        stem = name if lanes == 1 else f"{name}.lane{u}"
        per_lane.append({"lane": u, **lane_errors(Path(users[u][index]["fixture"]), decrypted, stem, tol)})
    worst = {k: max(l["output"][k] for l in per_lane) for k in ("max_abs_error", "relative_l2_error")}
    state = layer.get("state_refresh")
    repeats = [next(l for l in r["layers"] if l["block_name"] == name)["eval_ms"] for r in run["online_repeats"]]
    return {
        "block_name": name,
        "block_type": layer["block_type"],
        "layer_index": layer["layer_index"],
        "mode": layer["mode"],
        "lanes": lanes,
        "online_s_per_batch": layer["eval_ms"] / 1000,
        "online_s_per_user": layer["eval_ms"] / 1000 / lanes,
        "online_repeats_s_per_batch": [ms / 1000 for ms in repeats],
        "ops_per_batch": layer["ops"],
        "phases": layer["phases"],
        "refreshes": layer["refreshes"],
        "min_levels_left": layer["min_levels_left"],
        "output_levels_left": layer["output_levels_left"],
        "jit": layer["jit"],
        "state_refresh": state,
        "setup": {k: run["setup"][k] for k in ("setup_ms", "diagonals_gpu_encoded", "gpu_encoded_gib", "budget_gib",
                                               "budget_exhausted")},
        "weights": run["weights"],
        "memory": run["memory"],
        "prime_ms": run["prime"]["ms"],
        "lanes_errors": per_lane,
        "worst_lane_output": worst,
        "worst_lane_ssm_state": {k: max(l["ssm_state"][k] for l in per_lane) for k in ("max_abs_error", "relative_l2_error")}
        if "ssm_state" in per_lane[0] else None,
        "all_lanes_passed": all(l["passed"] for l in per_lane),
        "fixture_sha256": [_sha(Path(users[u][index]["fixture"])) for u in range(lanes)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu-binary", type=Path, required=True)
    ap.add_argument("--lanes", type=int, required=True)
    ap.add_argument("--fixtures-from", type=Path, action="append", required=True, help="one directory per user")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--blocks", default="", help="comma list of block names to run (default: every fixture)")
    ap.add_argument("--boot-preset", default="slim")
    ap.add_argument("--correct-sites", default="gated,cubic")
    ap.add_argument("--online-repeats", type=int, default=3)
    ap.add_argument("--reserve-gb", type=float, default=12.0)
    ap.add_argument("--cache-gb", type=float, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    if len(args.fixtures_from) < args.lanes:
        raise SystemExit(f"--lanes {args.lanes} needs {args.lanes} --fixtures-from directories")
    keep = [b for b in args.blocks.split(",") if b]
    users = []
    for d in args.fixtures_from[:args.lanes]:
        records = json.loads((d / "records.json").read_text())
        users.append([r for r in records if not keep or r["block_name"] in keep])
    names = [r["block_name"] for r in users[0]]
    if any([r["block_name"] for r in u] != names for u in users):
        raise SystemExit("every user's fixtures must hold the same blocks in the same order")

    tag, lanes = args.tag, args.lanes
    decrypted = args.work_dir / f"decrypted_{tag}"
    decrypted.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.work_dir / f"gpu_report_{tag}.json"
    cmd = [str(args.gpu_binary), "--mode", "blocks", "--fixtures", ",".join(r["fixture"] for r in users[0]),
           "--out", str(report_path), "--decrypted-dir", str(decrypted), "--reserve-gb", str(args.reserve_gb),
           "--preset", args.boot_preset, "--correct-sites", args.correct_sites,
           "--online-repeats", str(args.online_repeats),
           *(["--cache-gb", str(args.cache_gb)] if args.cache_gb is not None else []),
           *(["--lanes", str(lanes), "--lane-fixtures", ";".join(",".join(r["fixture"] for r in u) for u in users[1:])]
             if lanes > 1 else [])]
    log_path = args.out_dir / f"verifier_{tag}.log"
    t0 = time.time()
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    run_s = time.time() - t0
    report = json.loads(report_path.read_text()) if report_path.exists() else {"ok": False, "error": "no report"}
    if proc.returncode != 0 or not report.get("ok"):
        print(log_path.read_text()[-6000:], file=sys.stderr)
        raise SystemExit(f"ws5_gpu_verify failed: {report.get('error')}")

    blocks = [block_entry(run, users, i, lanes, decrypted, args.tol) for i, run in enumerate(report["runs"])]
    receipt = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "git": _git(),
        "lanes": lanes,
        "layout": "user u's virtual slot v at physical slot v * B + u (B = lanes); the MLP runs on the batch's "
                  "virtual slots, Mamba and attention share the norm and their weights' diagonals and run a circuit "
                  "per user between them" if lanes > 1 else "one user (the unbatched B = 1 circuit)",
        "comparison": "each lane's decrypted output vs that user's PyTorch polynomial student output (alpha=1, eval "
                      "mode, fp32) on its own prompt, compared in float64",
        "pass_rule": "a lane passes when its output (and its new and refreshed SSM state) has max_abs_error < tol or "
                     "relative_l2_error < tol",
        "tolerance": args.tol,
        "users": [{"lane": u, "fixtures": str(args.fixtures_from[u]), "prompt": users[u][0].get("prompt"),
                   "prompt_tokens": users[u][0].get("prompt_tokens")} for u in range(lanes)],
        "backend": report["backend"],
        "self_check": report["self_check"],
        "jit_check": report.get("jit_check"),
        "memory_after_keygen": report.get("memory_after_keygen"),
        "host": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "timing_s": {"keygen": report["keygen_ms"] / 1000, "gpu_verify": run_s},
        "blocks": blocks,
        "all_passed": all(b["all_lanes_passed"] for b in blocks),
    }
    out = args.out_dir / f"receipt_{tag}.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    for b in blocks:
        w = b["worst_lane_output"]
        print(f"B={lanes} {b['block_name']}: {b['online_s_per_batch']:.3f} s/batch {b['online_s_per_user']:.3f} s/user "
              f"worst lane max_abs={w['max_abs_error']:.2e} rel_l2={w['relative_l2_error']:.2e} "
              f"bootstraps={b['ops_per_batch']['bootstraps']} encodes={b['ops_per_batch']['diagonal_encodes']} "
              f"passed={b['all_lanes_passed']}")
    print(f"receipt: {out}")
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
