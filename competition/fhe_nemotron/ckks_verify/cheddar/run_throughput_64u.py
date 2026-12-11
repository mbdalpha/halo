"""Throughput mode: G independent one-GPU verifiers, each a batch of B users (64 users on an 8-GPU node at B = 8).

    python competition/fhe_nemotron/ckks_verify/cheddar/run_throughput_64u.py --gpu-binary <cheddar_verify> \
        --fixtures-from /fix/b42-u0/fixtures_b42-u0 ... --fixtures-from /fix/b42-u7/fixtures_b42-u7 \
        --out-dir <dir> --tag throughput_8x8 [--gpus 8 --users-per-gpu 8 --online-repeats 4 --verifier-args "..."]

Process r runs ckks_verify/batched_verify.py --stack --gpus 1 --lanes B with CUDA_VISIBLE_DEVICES=r, on the users of
--fixtures-from rotated by r (lane u holds user (u + r) mod n), so every GPU evaluates the whole 42-layer stack for its
own batch, never decrypted between layers, and checks every lane against that user's PyTorch chain. Nothing is shared
between processes but the node.

Throughput is measured on the wall clock while every process is in its online passes at once: the window from the
latest first-pass start to the earliest last-pass end (each verifier reports its passes' Unix start and end). A
process's rate is B tokens per pass period over its passes wholly inside the window (B (n - 1) / (last start - first
start), or B over the one pass's duration), so the gaps between passes count; the aggregate is their sum. With no
common window the script says so and reports only each process's rate alone. Parity is per user lane: the next
token's top-1 and top-5 against that user's PyTorch chain, and every layer within tolerance. The receipt,
receipt_<tag>.json, keeps each process's receipt path, passes and lanes.

--dry-run prints the commands. On a node whose GPUs cannot hold B users' state, lower --users-per-gpu.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BATCHED = Path(__file__).resolve().parent.parent / "batched_verify.py"


def _command(a: argparse.Namespace, r: int) -> tuple[list[str], dict[str, str], str]:
    n = len(a.fixtures_from)
    users = [a.fixtures_from[(u + r) % n] for u in range(a.users_per_gpu)]
    tag = f"{a.tag}-gpu{r}"
    cmd = [sys.executable, str(BATCHED), "--gpu-binary", str(a.gpu_binary), "--lanes", str(a.users_per_gpu),
           "--stack", "--gpus", "1", "--work-dir", str(a.out_dir / "work" / f"gpu{r}"), "--out-dir", str(a.out_dir),
           "--tag", tag, "--online-repeats", str(a.online_repeats), "--boot-preset", a.boot_preset,
           "--correct-sites", a.correct_sites, "--cache-gb", "0", "--reserve-gb", str(a.reserve_gb),
           "--verifier-args", a.verifier_args, *[x for d in users for x in ("--fixtures-from", str(d))]]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(r), "WS5_GPUS": "1"}
    return cmd, env, tag


def _passes(work: Path, tag: str) -> list[dict[str, Any]]:
    report = json.loads((work / f"gpu_report_{tag}.json").read_text())
    return report["runs"][0]["online_repeats"]


def aggregate(a: argparse.Namespace, procs: list[dict[str, Any]]) -> dict[str, Any]:
    B = a.users_per_gpu
    for p in procs:
        p["passes"] = [{"start_unix": x["start_unix"], "end_unix": x["end_unix"], "s": x["total_ms"] / 1000}
                       for x in _passes(a.out_dir / "work" / f"gpu{p['rank']}", p["tag"])]
        receipt = json.loads((a.out_dir / f"receipt_{p['tag']}.json").read_text())
        stack = receipt["stack"]
        p["receipt"] = str(a.out_dir / f"receipt_{p['tag']}.json")
        p["s_per_batch_last_pass"] = stack["online_s_per_batch"]
        p["tok_per_s_alone"] = B / stack["online_s_per_batch"]
        p["lanes"] = [{"lane": ln["lane"], "fixtures": receipt["users"][ln["lane"]]["fixtures"],
                       "top1_agree": (ln.get("next_token") or {}).get("top1", {}).get("agree"),
                       "top5_same_order": (ln.get("next_token") or {}).get("top5", {}).get("same_order"),
                       "layers_passed": ln.get("layers_passed"),
                       "final_layer_rel_l2": ln["final_layer"]["relative_l2_error"]} for ln in stack["lanes"]]
    start = max(p["passes"][0]["start_unix"] for p in procs)
    end = min(p["passes"][-1]["end_unix"] for p in procs)
    window = end - start
    out: dict[str, Any] = {"window_s": window, "window_start_unix": start, "window_end_unix": end}
    if window > 0:
        rates, inside = [], []
        for p in procs:
            xs = [x for x in p["passes"] if x["start_unix"] >= start and x["end_unix"] <= end]
            inside.append(len(xs))
            if len(xs) >= 2:
                rates.append(B * (len(xs) - 1) / (xs[-1]["start_unix"] - xs[0]["start_unix"]))
            elif xs:
                rates.append(B / (xs[0]["end_unix"] - xs[0]["start_unix"]))
            else:
                rates.append(None)
        out |= {"passes_inside_window": inside, "tok_per_s_by_process": rates,
                "tok_per_s_aggregate": sum(r for r in rates if r) if all(rates) else None,
                "note": "each process's rate over its passes wholly inside the window in which all processes ran "
                        "passes; None where a process had no pass inside it"}
    else:
        out["note"] = "the processes' online passes never all overlapped: no concurrent throughput (see per-process)"
    out["tok_per_s_sum_of_processes_last_pass"] = sum(p["tok_per_s_alone"] for p in procs)
    lanes = [ln for p in procs for ln in p["lanes"]]
    out["users"] = len(lanes)
    out["top1_agree"] = f"{sum(bool(ln['top1_agree']) for ln in lanes)}/{len(lanes)}"
    out["top5_same_order"] = f"{sum(bool(ln['top5_same_order']) for ln in lanes)}/{len(lanes)}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu-binary", type=Path, required=True)
    ap.add_argument("--fixtures-from", type=Path, action="append", required=True,
                    help="one 42-layer user export per flag (batched_modal.py::export_stack)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--users-per-gpu", type=int, default=8)
    ap.add_argument("--online-repeats", type=int, default=4)
    ap.add_argument("--boot-preset", default="slim")
    ap.add_argument("--correct-sites", default="gated,cubic")
    ap.add_argument("--reserve-gb", type=float, default=6.0)
    ap.add_argument("--verifier-args", default="",
                    help="passed to every ws5_gpu_verify (--op-sync 0 measured no gain on one H100: A/B it here)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds before every process is stopped")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.users_per_gpu & (a.users_per_gpu - 1):
        raise SystemExit("--users-per-gpu is a power of two (the batch layout)")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [_command(a, r) for r in range(a.gpus)]
    if a.dry_run:
        for cmd, env, _ in runs:
            print(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(cmd)}")
        return 0
    t0 = time.time()
    procs = []
    for r, (cmd, env, tag) in enumerate(runs):
        log = (a.out_dir / f"launcher_{tag}.log").open("w")
        procs.append({"rank": r, "tag": tag, "command": cmd, "log": log,
                      "proc": subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)})
    while any(p["proc"].poll() is None for p in procs) and time.time() - t0 < a.timeout:
        time.sleep(5)
    for p in procs:
        if p["proc"].poll() is None:
            os.killpg(p["proc"].pid, 15)
            p["proc"].wait()
        p["log"].close()
        p["exit"] = p["proc"].returncode
    wall = time.time() - t0
    failed = [p["tag"] for p in procs if p["exit"] != 0]
    result = {"error": f"processes failed: {failed} (see launcher_<tag>.log)"} if failed else aggregate(a, procs)
    receipt = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "mode": f"{a.gpus} independent processes x 1 GPU x {a.users_per_gpu} users (CUDA_VISIBLE_DEVICES=r), "
                "42-layer encrypted stack each",
        "host": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "launcher_wall_s": wall,
        "result": result,
        "processes": [{k: v for k, v in p.items() if k not in ("proc", "log")} for p in procs],
    }
    path = a.out_dir / f"receipt_{a.tag}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(f"receipt: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
