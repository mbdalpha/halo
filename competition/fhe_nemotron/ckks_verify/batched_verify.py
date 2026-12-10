"""Evaluate Nemotron blocks on CKKS ciphertexts that each hold a batch of B users, and check every user's lane.

    python competition/fhe_nemotron/ckks_verify/batched_verify.py --gpu-binary BIN --lanes 8 \
        --fixtures-from /fix/batch-u0/fixtures_batch-u0 --fixtures-from /fix/batch-u1/fixtures_batch-u1 ... \
        --work-dir /tmp/batch --out-dir /tmp/out --tag cheddar_batched_b8 \
        [--boot-preset slim --correct-sites gated,cubic --online-repeats 3 --cache-gb G]
        [--stack --gpus G --verifier-args "--cold-first 1"]

With --stack the users' fixtures are consecutive layers (a 42-layer export, batched_modal.py::export_stack) and the
batch runs them as one encrypted stack, never decrypted between layers (ws5_gpu_verify --mode stack). Every lane's
every layer is compared with that user's PyTorch chain, and each user's next token is decoded from its lane of the last
layer through the circuit's final norm and lm_head (head.json: user 0's weights, the user's own references).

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
import functools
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


def _head_norm(h: np.ndarray, cfg: dict[str, Any], gain: np.ndarray) -> np.ndarray:
    """The circuit's polynomial final norm as the CKKS circuit evaluates it (verify_ckks_blocks._head_norm)."""
    v = float(np.mean(h * h)) + cfg["eps"]
    lo, hi = float(np.ravel(cfg["v_min"])[0]), float(np.ravel(cfg["v_max"])[0])
    y = float(np.polynomial.chebyshev.chebval((2 * v - lo - hi) / (hi - lo), cfg["cheb_coeffs"]))
    for _ in range(cfg["newton_steps"]):
        y *= 1.5 - 0.5 * v * y * y
    return h * y * gain


@functools.lru_cache(maxsize=1)
def head_weights(head0: Path) -> tuple[np.ndarray, np.ndarray]:
    """User 0's lm_head [vocab x hidden] and final-norm gain, loaded once for every lane."""
    h0 = json.loads(head0.read_text())
    bin_path = head0.with_name(h0["weights_file"])
    return (_load_tensor(h0, bin_path, "lm_head").reshape(h0["tensors"]["lm_head"]["shape"]),
            _load_tensor(h0, bin_path, "norm_weight"))


def next_token(head0: Path, head_u: Path, decrypted: np.ndarray) -> dict[str, Any]:
    """User u's next token from its lane of the last layer, and from its PyTorch chain's last hidden state, through the
    circuit's final norm and lm_head in float64 (the client's side: it decrypts its own last hidden state). The weights
    are user 0's head fixture's (every lane shares them); the hidden state, logits and references are user u's."""
    hu = json.loads(head_u.read_text())
    w, gain = head_weights(head0)
    hidden = _load_tensor(hu, head_u.with_name(hu["weights_file"]), "hidden")
    pytorch_logits = _load_tensor(hu, head_u.with_name(hu["weights_file"]), "logits")

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max())
        return e / e.sum()

    ref, dec = w @ _head_norm(hidden, hu["norm"], gain), w @ _head_norm(decrypted, hu["norm"], gain)
    top_ref, top_dec = [int(i) for i in np.argsort(-ref)[:5]], [int(i) for i in np.argsort(-dec)[:5]]
    p, q = softmax(ref), softmax(dec)
    known = {i: t for r in hu["references"].values() for i, t in zip(r["ids"], r["tokens"], strict=True)}
    return {
        "head_vs_pytorch_logits_max_abs": float(np.max(np.abs(ref - pytorch_logits))),
        "logits_errors": errors(dec, ref),
        "top1": {"decrypted": top_dec[0], "pytorch_chain": top_ref[0], "agree": top_dec[0] == top_ref[0],
                 "decrypted_token": known.get(top_dec[0])},
        "top5": {"decrypted": top_dec, "pytorch_chain": top_ref, "same_order": top_dec == top_ref,
                 "overlap": len(set(top_dec) & set(top_ref)), "decrypted_tokens": [known.get(i) for i in top_dec]},
        "top1_logit_margin_pytorch": float(np.sort(ref)[-1] - np.sort(ref)[-2]),
        "kl_pytorch_to_decrypted": float(np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300)))),
        "decrypted_top1_agrees_with": {k: top_dec[0] == v["ids"][0] for k, v in hu["references"].items()},
    }


def tokens_per_refresh(layer: dict[str, Any]) -> int:
    """A Mamba layer's SSM state refresh serves its gated refresh's levels left + 1 tokens (as summarize-gpu counts)."""
    gated = next(r for r in layer["refreshes"] if r["site"].endswith(":gated"))
    return gated["levels_left_before"] + 1


def stack_entry(report: dict[str, Any], users: list[list[dict[str, Any]]], fixture_dirs: list[Path], lanes: int,
                decrypted: Path, tol: float) -> dict[str, Any]:
    """The batch's stack run: per lane, every layer's errors against that user's PyTorch chain and its next token;
    the batch's latency (s per batch, amortized s per token, aggregate tok/s, with the SSM state refresh) and its
    wall time on GPU 0 by block type and phase."""
    run = report["runs"][0]
    layers = run["online"]["layers"]
    suffix = (lambda u: "") if lanes == 1 else (lambda u: f".lane{u}")
    lanes_out, finals = [], []
    for u in range(lanes):
        per_layer = []
        for i, layer in enumerate(layers):
            e = lane_errors(Path(users[u][i]["fixture"]), decrypted, f"stack_{layer['block_name']}{suffix(u)}", tol)
            per_layer.append({"layer_index": layer["layer_index"], "block_type": layer["block_type"], **e})
        final = np.fromfile(decrypted / f"stack_{layers[-1]['block_name']}{suffix(u)}.output.f64", dtype="<f8")
        finals.append(final)
        lanes_out.append({
            "lane": u,
            "layers_passed": sum(l["passed"] for l in per_layer),
            "layers": len(per_layer),
            "final_layer": per_layer[-1]["output"],
            "next_token": next_token(fixture_dirs[0] / "head.json", fixture_dirs[u] / "head.json", final)
            if (fixture_dirs[u] / "head.json").exists() else None,
            "per_layer": per_layer,
        })
    # Leakage: each lane against every other user's last-layer reference (a lane holding another user's values, or
    # a mix, would sit near one of them).
    expected = [_load_tensor(json.loads(Path(users[u][-1]["fixture"]).read_text()),
                             Path(users[u][-1]["fixture"]).with_name(
                                 json.loads(Path(users[u][-1]["fixture"]).read_text())["weights_file"]),
                             "expected_output") for u in range(lanes)]
    leakage = [{"lane": u, "own_rel_l2": errors(finals[u], expected[u])["relative_l2_error"],
                "nearest_other_user_rel_l2": min((errors(finals[u], expected[v])["relative_l2_error"]
                                                  for v in range(lanes) if v != u), default=None)}
               for u in range(lanes)]
    online_s = run["online"]["total_ms"] / 1000
    refresh_s = sum(l["state_refresh"]["ms"] for l in layers if l.get("state_refresh")) / 1000
    tokens = tokens_per_refresh(next(l for l in layers if l["block_type"] == "mamba"))
    by_type: dict[str, dict[str, float]] = {}
    for layer in layers:
        t = by_type.setdefault(layer["block_type"], {"layers": 0, "eval_s": 0.0, "matvec_s": 0.0,
                                                     "bootstraps": 0, "bootstrap_device_s": 0.0})
        t["layers"] += 1
        t["eval_s"] += layer["eval_ms"] / 1000
        t["matvec_s"] += layer["ops"].get("matvec_ms", 0) / 1000
        t["bootstraps"] += layer["ops"]["bootstraps"]
        t["bootstrap_device_s"] += layer["ops"]["bootstrap_ms"] / 1000
        for k, v in layer["phases"].items():
            if k.endswith("_ms") and isinstance(v, (int, float)):
                t[f"phase_{k[:-3]}_s"] = t.get(f"phase_{k[:-3]}_s", 0.0) + v / 1000
    return {
        "layers_run": [l["layer_index"] for l in layers],
        "online_s_per_batch": online_s,
        "s_per_token_amortized": online_s / lanes,
        "tok_per_s_aggregate": lanes / online_s,
        "online_repeats": [{k: v for k, v in r.items() if k != "layers"} | {"total_s": r["total_ms"] / 1000}
                           for r in run["online_repeats"]],
        "state_refresh": {"event_s_per_batch": refresh_s, "tokens_per_refresh": tokens,
                          "s_per_batch_token": refresh_s / tokens},
        "s_per_token_amortized_with_refresh": (online_s + refresh_s / tokens) / lanes,
        "tok_per_s_aggregate_with_refresh": lanes / (online_s + refresh_s / tokens),
        "bootstraps_per_batch": sum(l["ops"]["bootstraps"] for l in layers),
        "by_block_type": by_type,
        "constants": run.get("constants"),
        "setup": {k: run["setup"].get(k) for k in ("setup_ms", "diagonals_gpu_encoded", "gpu_encoded_gib", "budget_gib")},
        "prime_ms": run["prime"]["ms"],
        "memory": run["memory"],
        "weights": run["weights"],
        "lanes": lanes_out,
        "leakage": leakage,
        "all_lanes_top1_agree": all(l["next_token"] and l["next_token"]["top1"]["agree"] for l in lanes_out),
        "all_lanes_top5_same_order": all(l["next_token"] and l["next_token"]["top5"]["same_order"] for l in lanes_out),
        "layers_passed_per_lane": [l["layers_passed"] for l in lanes_out],
    }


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
    ap.add_argument("--stack", action="store_true", help="one encrypted stack over the fixtures' consecutive layers")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--verifier-args", default="", help="more ws5_gpu_verify flags, passed through")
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
    cmd = [str(args.gpu_binary), "--mode", "stack" if args.stack else "blocks",
           "--fixtures", ",".join(r["fixture"] for r in users[0]), "--gpus", str(args.gpus), *args.verifier_args.split(),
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

    if args.stack:
        return write_stack_receipt(args, report, users, run_s, decrypted)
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


def write_stack_receipt(args: argparse.Namespace, report: dict[str, Any], users: list[list[dict[str, Any]]],
                        run_s: float, decrypted: Path) -> int:
    lanes = args.lanes
    stack = stack_entry(report, users, args.fixtures_from[:lanes], lanes, decrypted, args.tol)
    receipt = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "git": _git(),
        "lanes": lanes,
        "gpus": args.gpus,
        "layout": "user u's virtual slot v at physical slot v * B + u (B = lanes); every layer's norm and matvecs run "
                  "on the batch (the matvecs' giant steps split over the GPUs), and each user's Mamba core, attention "
                  "row and MLP chunk activation runs on GPU u mod G with its own state there (Ops::fan_out)",
        "comparison": "each lane's decrypted layer outputs vs that user's PyTorch polynomial student chain on its own "
                      "prompt (fp32, compared in float64); the next token through the circuit's final norm and lm_head",
        "pass_rule": "a layer passes when its output (and its new and refreshed SSM state) has max_abs_error < tol or "
                     "relative_l2_error < tol",
        "tolerance": args.tol,
        "users": [{"lane": u, "fixtures": str(args.fixtures_from[u]), "prompt": users[u][0].get("prompt"),
                   "prompt_tokens": users[u][0].get("prompt_tokens")} for u in range(lanes)],
        "backend": report["backend"],
        "self_check": report["self_check"],
        "jit_check": report.get("jit_check"),
        "multi_gpu": report.get("multi_gpu"),
        "memory_after_keygen": report.get("memory_after_keygen"),
        "host": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "timing_s": {"keygen": report["keygen_ms"] / 1000, "gpu_verify": run_s},
        "stack": stack,
    }
    out = args.out_dir / f"receipt_{args.tag}.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"B={lanes} G={args.gpus}: {stack['online_s_per_batch']:.2f} s/batch, {stack['s_per_token_amortized']:.3f} "
          f"s/token amortized ({stack['tok_per_s_aggregate']:.4f} tok/s), with refresh "
          f"{stack['s_per_token_amortized_with_refresh']:.3f}; layers passed per lane {stack['layers_passed_per_lane']}; "
          f"top-1 all agree {stack['all_lanes_top1_agree']}, top-5 same order {stack['all_lanes_top5_same_order']}")
    for l in stack["lanes"]:
        nt = l["next_token"] or {"top1": {"decrypted_token": None, "agree": None}, "top5": {"same_order": None}}
        print(f"  lane {l['lane']}: final rel_l2 {l['final_layer']['relative_l2_error']:.2e} top1 "
              f"{nt['top1']['decrypted_token']!r} agree={nt['top1']['agree']} top5 same={nt['top5']['same_order']}")
    print(f"receipt: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
