"""Write results/ckks/receipt_cheddar_turbo_8xh100_b8.json from the two 8x H100 B = 8 attempts' progress logs. Neither
attempt finished: both ran their passes and were stopped before decryption, so this record holds the measured per-layer
online times only, and no parity.

    python3 competition/fhe_nemotron/ckks_verify/cheddar/b8_partial.py

Stdlib only. Each log holds ws5_gpu_verify's "[gpu] <block> <ms> ms, bootstraps ..." lines, 42 per pass in pass order:
the prime pass first, then the online passes. A pass's time is the sum of its layers' wall times on GPU 0 (in the
finished B = 1 runs that sum is within 1.5% of the pass's measured interval).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "ckks"
LOGS = RESULTS / "logs_turbo_8xh100_b8"
LANES = 8
LINE = re.compile(r"\[gpu\] (\S+) ([0-9.]+) ms, bootstraps (\d+), diagonal encodes (\d+), jit encode ([0-9.]+) ms, "
                  r"mac ([0-9.]+) ms")

ATTEMPTS = {
    "attempt1_gpu_lines.txt": {
        "when_utc": "2026-12-10 21:46-21:54",
        "spec": "batched_verify --lanes 8 --stack --gpus 8 --online-repeats 2 --cache-gb 0 --verifier-args "
                "'--cold-first 1' (commit 44004857)",
        "passes": ["prime", "online, cold (every device's constant cache dropped first)"],
        "stopped": "the suite step's 720 s timeout, while the second online pass encrypted the carried state: each pass "
                   "encrypted all 8 users' state on GPU 0, about 190 s (fixed in f55036cd, Ops::encrypt_on)",
    },
    "attempt2_gpu_lines.txt": {
        "when_utc": "2026-12-10 22:14-22:19",
        "spec": "batched_verify --lanes 8 --stack --gpus 8 --online-repeats 1 --cache-gb 0 (commit f55036cd)",
        "passes": ["prime", "online (constants cached by the prime pass; those met at a new level encoded once)"],
        "stopped": "the container's 300 s timeout, in the SSM state refresh: with each user's state on its own GPU, "
                   "refresh_state refreshed user by user, so the GPUs took turns (fixed after this run: one "
                   "refresh_held call for every user)",
    },
}


def passes(path: Path) -> list[list[dict]]:
    layers = []
    for line in path.read_text().splitlines():
        m = LINE.search(line)
        if m:
            layers.append({"block_name": m[1], "eval_ms": float(m[2]), "bootstraps": int(m[3]),
                           "diagonal_encodes": int(m[4]), "jit_encode_ms": float(m[5]), "jit_mac_ms": float(m[6])})
    if len(layers) % 42:
        raise SystemExit(f"{path}: {len(layers)} layer lines, not whole 42-layer passes")
    return [layers[i:i + 42] for i in range(0, len(layers), 42)]


def main() -> int:
    attempts = []
    for name, info in ATTEMPTS.items():
        out = []
        for label, layers in zip(info["passes"], passes(LOGS / name), strict=True):
            s = sum(l["eval_ms"] for l in layers) / 1000
            out.append({"pass": label, "s_per_batch": s, "s_per_token_amortized": s / LANES,
                        "tok_per_s_aggregate": LANES / s, "bootstraps": sum(l["bootstraps"] for l in layers),
                        "layers": layers})
        attempts.append({"log": f"logs_turbo_8xh100_b8/{name}", **info, "pass_times": out})
    best = attempts[1]["pass_times"][1]
    record = {
        "status": "incomplete: online timings only; no lane was decrypted, so no parity, no SSM state refresh time and "
                  "no next token for this run",
        "lanes": LANES,
        "gpus": 8,
        "runner": "Modal container gpu=H100!:8 (8x NVIDIA H100 80GB HBM3), cpu=24",
        "fixtures": "the 42-layer P3 stack of 8 users (batched_modal.py::export_stack: user 0 in full, users 1-7 lane "
                    "fixtures), mbdalpha/nemotron-3-nano-4b-fhe @ 028bf61efe95ac2543b7d01eaa7e7c9d4381da48",
        "online_s_per_batch": best["s_per_batch"],
        "s_per_token_amortized": best["s_per_token_amortized"],
        "tok_per_s_aggregate": best["tok_per_s_aggregate"],
        "cold_online_s_per_batch": attempts[0]["pass_times"][1]["s_per_batch"],
        "parity_evidence_elsewhere": [
            "plaintext stand-in, exact arithmetic: G = 8, B = 8 lanes equal G = 1, B = 1 within 4.6e-14 (P3 Mamba 0, "
            "MLP 1, attention 12)",
            "2x H100 smoke (receipts not kept; /tmp logs): layers 10-12 of users 0 and 1 at B = 2 on 2 GPUs with "
            "fan-out, every lane's every layer within 1e-4 (final rel L2 7.0e-5, 7.5e-5), 1.06-1.09 rel L2 from the "
            "other user's reference",
        ],
        "attempts": attempts,
    }
    path = RESULTS / "receipt_cheddar_turbo_8xh100_b8.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    for a in attempts:
        print(a["log"], [(p["pass"][:6], round(p["s_per_batch"], 2), round(p["s_per_token_amortized"], 3))
                         for p in a["pass_times"]])
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
