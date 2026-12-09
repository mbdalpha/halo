"""Export polynomial-student blocks, evaluate them on CKKS ciphertexts, compare, write a receipt.

    python competition/fhe_nemotron/verify_ckks_blocks.py --layers 0,1,12 --work-dir /tmp/ckks

runs ``export_ckks_blocks.export_blocks``, builds and runs ``ckks_verify`` (Go, Lattigo v6) on
the fixtures, compares the decrypted outputs with the PyTorch student's outputs in float64, and
writes ``receipt_<tag>.json`` plus the verifier log to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.fhe_nemotron.export_ckks_blocks import DEFAULT_PROMPT, export_blocks
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION

_PKG = Path(__file__).resolve().parent
_GO_DIR = _PKG / "ckks_verify"


def _load_tensor(fixture: dict[str, Any], bin_path: Path, name: str) -> np.ndarray:
    ref = fixture["tensors"][name]
    data = np.fromfile(bin_path, dtype="<f8", count=ref["length"], offset=ref["offset_bytes"])
    return data.reshape(ref["shape"])


def _errors(observed: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    diff = observed.astype(np.float64) - expected.astype(np.float64)
    ref_norm = float(np.linalg.norm(expected))
    ref_max = float(np.max(np.abs(expected)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "max_abs_error": max_abs,
        "relative_l2_error": float(np.linalg.norm(diff)) / ref_norm if ref_norm > 0 else float("nan"),
        "max_abs_error_over_ref_max_abs": max_abs / ref_max if ref_max > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "ref_max_abs": ref_max,
        "ref_rms": float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))),
        "num_values": int(expected.size),
    }


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=_PKG, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain", "--", "."))}


def _block_entry(record: dict[str, Any], go_block: dict[str, Any], decrypted_dir: Path, tol: float) -> dict[str, Any]:
    fixture_path = Path(record["fixture"])
    fixture = json.loads(fixture_path.read_text())
    bin_path = fixture_path.with_name(fixture["weights_file"])
    name = fixture["block_name"]
    expected = _load_tensor(fixture, bin_path, "expected_output").reshape(-1)
    observed = np.fromfile(decrypted_dir / f"{name}.output.f64", dtype="<f8")
    errors = _errors(observed, expected)
    passed = errors["max_abs_error"] < tol
    state_errors = None
    if "expected_ssm_state" in fixture["tensors"]:
        exp_state = _load_tensor(fixture, bin_path, "expected_ssm_state").reshape(-1)
        obs_state = np.fromfile(decrypted_dir / f"{name}.ssm_state.f64", dtype="<f8")
        state_errors = _errors(obs_state, exp_state)
        passed = passed and state_errors["max_abs_error"] < tol
    spec = go_block["security_spec"]
    dims = {k: fixture[k] for k in (
        "hidden_size", "intermediate_size", "mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size",
        "conv_kernel", "num_attention_heads", "num_key_value_heads", "head_dim", "seq_len",
    ) if k in fixture}
    return {
        "block_name": name,
        "layer_index": fixture["layer_index"],
        "block_type": fixture["block_type"],
        "mode": go_block["mode"],
        "preset": fixture["preset"],
        "dims": dims,
        "input": {k: record[k] for k in ("input_source", "prompt_tokens", "token_index", "prefix_tokens") if k in record},
        "coefficients": record["coefficients"],
        "pytorch_domain_telemetry": record["pytorch_domain_telemetry"],
        "ckks": {
            "profile": spec["profile"],
            "log_n": spec["log_n"],
            "ring_degree": spec["ring_degree"],
            "slots_used": go_block["slots"],
            "log_default_scale": spec["log_default_scale"],
            "log_qp": spec["log_qp"],
            "max_128bit_log_qp": spec["max_128bit_log_qp"],
            "max_128bit_log_qp_source": spec["max_128bit_log_qp_source"],
            "secret_distribution": spec["secret_distribution"],
            "error_sigma": spec["error_sigma"],
            "max_level": go_block["max_level"],
            "levels_consumed": go_block["levels_consumed"],
            "bootstraps": go_block["bootstraps"],
            "galois_keys": go_block["galois_keys"],
        },
        "errors_vs_pytorch_student": errors,
        "ssm_state_errors_vs_pytorch_student": state_errors,
        "go_reported_max_abs_error": go_block["max_abs_error"],
        "timing_s": {
            "keygen": go_block["keygen_time_s"],
            "encrypt": go_block["encrypt_time_s"],
            "eval": go_block["eval_time_s"],
            "decrypt": go_block["decrypt_time_s"],
            "block_wall": go_block["wall_time_s"],
        },
        "fixture_sha256": go_block["fixture_sha256"],
        "tolerance_max_abs": tol,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", default="0,1,12")
    parser.add_argument("--work-dir", type=Path, required=True, help="fixtures, binary and decrypted outputs (large; keep out of git)")
    parser.add_argument("--out-dir", type=Path, default=_PKG / "results" / "ckks")
    parser.add_argument("--tag", default=None, help="receipt name suffix; defaults to <real|tiny>-<profile>")
    parser.add_argument("--profile", default="full16", choices=["fast14", "fast15", "full16"])
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--fhe-config", type=Path, default=None)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--attn-seq-len", type=int, default=8)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()

    tag = args.tag or f"{'tiny' if args.tiny else 'real'}-{args.profile}"
    fixtures_dir = args.work_dir / "fixtures"
    decrypted_dir = args.work_dir / "decrypted"
    decrypted_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    t0 = time.time()
    records = export_blocks(
        out_dir=fixtures_dir,
        layers=[int(v) for v in args.layers.split(",") if v.strip()],
        model_id=args.model,
        revision=args.revision,
        fhe_config=args.fhe_config,
        preset=args.preset,
        prompt=args.prompt,
        attn_seq_len=args.attn_seq_len,
        tiny=args.tiny,
    )
    export_s = time.time() - t0

    t0 = time.time()
    binary = args.work_dir / "ckks_verify"
    subprocess.run(["go", "build", "-o", str(binary), "."], cwd=_GO_DIR, check=True)
    build_s = time.time() - t0

    t0 = time.time()
    go_report_path = args.work_dir / "go_report.json"
    log_path = args.out_dir / f"verifier_{tag}.log"
    cmd = [
        str(binary),
        "--fixtures", ",".join(r["fixture"] for r in records),
        "--profile", args.profile,
        "--tol", str(args.tol),
        "--workers", str(args.workers),
        "--out", str(go_report_path),
        "--decrypted-dir", str(decrypted_dir),
    ]
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    go_s = time.time() - t0
    if proc.returncode != 0:
        print(log_path.read_text(), file=sys.stderr)
        raise SystemExit(f"ckks_verify failed with exit code {proc.returncode}; log at {log_path}")

    go_report = json.loads(go_report_path.read_text())
    go_blocks = {b["block_name"]: b for b in go_report["blocks"]}
    blocks = [_block_entry(r, go_blocks[r["block_name"]], decrypted_dir, args.tol) for r in records]
    receipt = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "git": _git_state(),
        "model": {"id": args.model if not args.tiny else "tiny random NemotronH", "revision": args.revision if not args.tiny else None},
        "execution": {
            "scheme": "CKKS, Lattigo v6.2.0, leveled (no bootstrapping)",
            "encrypted": "block inputs, Mamba conv and SSM states; every activation stays a ciphertext until the final decrypt",
            "plaintext": "weights and polynomial coefficients (server-side constants)",
            "simulated": [],
            "caveat": "keygen, evaluation and decryption run in one process; the evaluator never decrypts intermediates",
        },
        "comparison": "decrypted CKKS output vs the PyTorch polynomial student (alpha=1, eval mode, fp32) on the same input, compared in float64",
        "tolerance_max_abs": args.tol,
        "all_passed": all(b["passed"] for b in blocks),
        "host": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "go_workers": go_report["workers"],
            "go_version": go_report["go_version"],
            "go_max_rss_bytes": go_report["max_rss_bytes"],
        },
        "timing_s": {"export": export_s, "go_build": build_s, "ckks_verify": go_s, "total": time.time() - started},
        "blocks": blocks,
    }
    receipt_path = args.out_dir / f"receipt_{tag}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    for b in blocks:
        e = b["errors_vs_pytorch_student"]
        print(
            f"{b['block_name']}: max_abs={e['max_abs_error']:.3e} rel_l2={e['relative_l2_error']:.3e} "
            f"levels={b['ckks']['levels_consumed']}/{b['ckks']['max_level']} eval={b['timing_s']['eval']:.1f}s passed={b['passed']}"
        )
    print(f"receipt: {receipt_path}")
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
