"""Export polynomial-student blocks, evaluate them on CKKS ciphertexts, compare, write a receipt.

    python competition/fhe_nemotron/verify_ckks_blocks.py --layers 0,1,12 --work-dir /tmp/ckks
    python competition/fhe_nemotron/verify_ckks_blocks.py --layers 0,1,2,3 --stack --profile boot16 --work-dir /tmp/ckks

runs ``export_ckks_blocks.export_blocks``, builds and runs ``ckks_verify`` (Go, Lattigo v6) on
the fixtures, compares the decrypted outputs with the PyTorch student's outputs in float64, and
writes ``receipt_<tag>.json`` plus the verifier log to ``--out-dir``. ``--stack`` pushes one
encrypted token through the layers without decrypting in between.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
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

_PKG = Path(__file__).resolve().parent
_GO_DIR = _PKG / "ckks_verify"


def _load_tensor(fixture: dict[str, Any], bin_path: Path, name: str) -> np.ndarray:
    ref = fixture["tensors"][name]
    dtype = ref.get("dtype", "f64")
    raw = np.fromfile(bin_path, dtype={"f64": "<f8", "f32": "<f4", "bf16": "<u2"}[dtype], count=ref["length"],
                      offset=ref["offset_bytes"])
    data = (raw.astype(np.uint32) << 16).view(np.float32) if dtype == "bf16" else raw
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


def _ckks_params(spec: dict[str, Any], go: dict[str, Any]) -> dict[str, Any]:
    out = {
        "profile": spec["profile"],
        "security_bits_claimed": spec["security_bits"],
        "log_n": spec["log_n"],
        "ring_degree": spec["ring_degree"],
        "slots_used": go["slots"],
        "log_default_scale": spec["log_default_scale"],
        "log_qp": spec["log_qp"],
        "max_128bit_log_qp": spec["max_128bit_log_qp"],
        "max_128bit_log_qp_source": spec["max_128bit_log_qp_source"],
        "secret_distribution": spec["secret_distribution"],
        "error_sigma": spec["error_sigma"],
        "max_level": go["max_level"],
        "galois_keys": go["galois_keys"],
        "bootstrapping": spec["bootstrapping"],
    }
    if spec["bootstrapping"]:
        out |= {
            "bootstrapping_log_qp": spec["boot_log_qp"],
            "bootstrapping_depth": spec["boot_depth"],
            "ephemeral_secret_hamming_weight": spec["ephemeral_secret_hamming_weight"],
            "bootstrapping_log_message_ratio": spec["boot_log_message_ratio"],
        }
    return out


def _layer_errors(fixture_path: Path, decrypted_dir: Path, name: str
                  ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Errors of the decrypted output, the new SSM state and (when the verifier refreshed it) the refreshed state."""
    fixture = json.loads(fixture_path.read_text())
    bin_path = fixture_path.with_name(fixture["weights_file"])
    expected = _load_tensor(fixture, bin_path, "expected_output").reshape(-1)
    errors = _errors(np.fromfile(decrypted_dir / f"{name}.output.f64", dtype="<f8"), expected)
    state_errors = refreshed_errors = None
    if "expected_ssm_state" in fixture["tensors"]:
        exp_state = _load_tensor(fixture, bin_path, "expected_ssm_state").reshape(-1)
        state_errors = _errors(np.fromfile(decrypted_dir / f"{name}.ssm_state.f64", dtype="<f8"), exp_state)
        refreshed = decrypted_dir / f"{name}.ssm_state_refreshed.f64"
        if refreshed.exists():
            refreshed_errors = _errors(np.fromfile(refreshed, dtype="<f8"), exp_state)
    return errors, state_errors, refreshed_errors


def _dims(fixture: dict[str, Any]) -> dict[str, Any]:
    keys = ("hidden_size", "intermediate_size", "mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size",
            "conv_kernel", "num_attention_heads", "num_key_value_heads", "head_dim", "seq_len")
    return {k: fixture[k] for k in keys if k in fixture}


def _block_entry(record: dict[str, Any], go_block: dict[str, Any], decrypted_dir: Path, tol: float) -> dict[str, Any]:
    fixture_path = Path(record["fixture"])
    fixture = json.loads(fixture_path.read_text())
    name = fixture["block_name"]
    errors, state_errors, _ = _layer_errors(fixture_path, decrypted_dir, name)
    passed = errors["max_abs_error"] < tol and (state_errors is None or state_errors["max_abs_error"] < tol)
    return {
        "block_name": name,
        "layer_index": fixture["layer_index"],
        "block_type": fixture["block_type"],
        "mode": go_block["mode"],
        "preset": fixture["preset"],
        "dims": _dims(fixture),
        "input": {k: record[k] for k in ("input_source", "prompt_tokens", "token_index", "prefix_tokens", "input_max_abs") if k in record},
        "coefficients": record["coefficients"],
        "pytorch_domain_telemetry": record["pytorch_domain_telemetry"],
        "ckks": _ckks_params(go_block["security_spec"], go_block) | {
            "levels_consumed": go_block["levels_consumed"],
            "bootstraps": go_block["bootstraps"],
            "bootstrap_time_s": go_block["bootstrap_time_s"],
            "max_refresh_log_range": go_block["max_refresh_log_range"],
            "op_counts": go_block["op_counts"],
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
            "phases": go_block.get("phase_times_s"),
        },
        "fixture_sha256": go_block["fixture_sha256"],
        "tolerance_max_abs": tol,
        "passed": passed,
    }


def _stack_entry(records: list[dict[str, Any]], go_stack: dict[str, Any], decrypted_dir: Path, tol: float) -> dict[str, Any]:
    layers = []
    for record, go_layer in zip(records, go_stack["layers"], strict=True):
        name = go_layer["block_name"]
        errors, state_errors, _ = _layer_errors(Path(record["fixture"]), decrypted_dir, f"stack_{name}")
        layers.append({
            "block_name": name,
            "layer_index": go_layer["layer_index"],
            "block_type": go_layer["block_type"],
            "mode": go_layer["mode"],
            "input": {k: record[k] for k in ("input_source", "prompt_tokens", "prefix_tokens", "input_max_abs") if k in record},
            "pytorch_domain_telemetry": record["pytorch_domain_telemetry"],
            "eval_time_s": go_layer["eval_time_s"],
            "state_encrypt_time_s": go_layer["state_encrypt_time_s"],
            "bootstraps": go_layer["bootstraps"],
            "bootstrap_time_s": go_layer["bootstrap_time_s"],
            "op_counts": go_layer["op_counts"],
            "output_level": go_layer["output_level"],
            "errors_vs_pytorch_student": errors,
            "ssm_state_errors_vs_pytorch_student": state_errors,
            "fixture_sha256": go_layer["fixture_sha256"],
        })
    final = layers[-1]["errors_vs_pytorch_student"]["max_abs_error"]
    return {
        "layers_run": [l["layer_index"] for l in layers],
        "ckks": _ckks_params(go_stack["security_spec"], go_stack) | {
            "bootstrap_key_bytes": go_stack["bootstrap_key_bytes"],
            "bootstraps": go_stack["bootstraps"],
            "bootstrap_time_s": go_stack["bootstrap_time_s"],
            "max_refresh_log_range": go_stack["max_refresh_log_range"],
        },
        "coefficients": records[0]["coefficients"],
        "timing_s": {
            "keygen": go_stack["keygen_time_s"],
            "input_encrypt": go_stack["input_encrypt_time_s"],
            "eval_total": go_stack["eval_time_s"],
            "decrypt_all_layers": go_stack["decrypt_time_s"],
            "wall": go_stack["wall_time_s"],
        },
        "layers": layers,
        "tolerance_max_abs_final_layer": tol,
        "passed": final < tol,
    }


NEMOTRON_LAYER_COUNTS = {"mamba": 21, "mlp": 17, "attention": 4}
ATTENTION_CONTEXTS = (8, 128, 512, 2048)


def gpu_seconds(ops: dict[str, float], bootstraps: float, gpu: dict[str, float], *, encode: bool) -> float:
    """Price counted CKKS primitives at one GPU's measured per-primitive medians (milliseconds), run one after
    another. A ct x ct product carries its relinearization and rescale; every other rescale is priced alone;
    scalar products are priced as plaintext products (an upper bound)."""
    rescale_ms = max(gpu["ptmul_rescale_ms"] - gpu["ptmul_ms"], 0.0)
    ms = (bootstraps * gpu["bootstrap_ms"] + ops["rotations"] * gpu["rotate_ms"]
          + ops["ct_muls"] * gpu["ctmul_relin_rescale_ms"] + (ops["pt_muls"] + ops["const_muls"]) * gpu["ptmul_ms"]
          + max(ops["rescales"] - ops["ct_muls"], 0) * rescale_ms + (ops["encodes"] * gpu["encode_ms"] if encode else 0.0))
    return ms / 1000.0


def extrapolate(stack: dict[str, Any], attention: dict[str, Any], leveled: dict[str, Any],
                gpu: dict[str, Any] | None = None) -> dict[str, Any]:
    """Per-token cost of all 42 layers from measured per-layer numbers (see ``method``)."""
    layers = stack["stack"]["layers"]
    ck = stack["stack"]["ckks"]
    t_boot = ck["bootstrap_time_s"] / ck["bootstraps"]

    def per_type(kind: str) -> dict[str, Any]:
        ls = [l for l in layers if l["block_type"] == kind]
        return {
            "layers_measured": [l["layer_index"] for l in ls],
            "eval_s": float(np.mean([l["eval_time_s"] for l in ls])),
            "bootstraps": float(np.mean([l["bootstraps"] for l in ls])),
            "op_counts": {k: float(np.mean([l["op_counts"][k] for l in ls])) for k in ls[0]["op_counts"]},
        }

    mamba, mlp = per_type("mamba"), per_type("mlp")
    blocks = {b["block_type"]: b for b in leveled["blocks"]}
    d_state = blocks["mamba"]["dims"]["ssm_state_size"]
    d_inner = blocks["mamba"]["dims"]["mamba_num_heads"] * blocks["mamba"]["dims"]["mamba_head_dim"]
    state_refresh = {"ciphertexts": d_state, "time_s": d_state * t_boot}

    attn = attention["blocks"][0]
    ph = attn["timing_s"]["phases"]
    tokens, pairs = ph["tokens"], ph["pairs"]
    a_tok = (ph["project_s"] + ph["finalize_s"]) / tokens
    a_pair = ph["pairs_s"] / pairs
    a_boot_tok = (ph["project_bootstraps"] + ph["finalize_bootstraps"]) / tokens
    a_boot_pair = ph["pairs_bootstraps"] / pairs

    n = NEMOTRON_LAYER_COUNTS
    per_context = {}
    for ctx_len in ATTENTION_CONTEXTS:
        attn_s = a_tok + ctx_len * a_pair
        total = n["mamba"] * (mamba["eval_s"] + state_refresh["time_s"]) + n["mlp"] * mlp["eval_s"] + n["attention"] * attn_s
        boots = (n["mamba"] * (mamba["bootstraps"] + d_state) + n["mlp"] * mlp["bootstraps"]
                 + n["attention"] * (a_boot_tok + ctx_len * a_boot_pair))
        per_context[str(ctx_len)] = {
            "attention_layer_s": attn_s,
            "total_s_per_token": total,
            "bootstraps_per_token": boots,
            "share_mamba_state_refresh": n["mamba"] * state_refresh["time_s"] / total,
        }
    gpu_part = None
    if gpu is not None:
        keys = ("rotations", "ct_muls", "pt_muls", "const_muls", "rescales", "encodes")
        tok_ops = {k: (ph[f"project_{k}"] + ph[f"finalize_{k}"]) / tokens for k in keys}
        pair_ops = {k: ph[f"pairs_{k}"] / pairs for k in keys}
        by_ctx = {}
        for encode in (False, True):
            g_mamba = gpu_seconds(mamba["op_counts"], mamba["bootstraps"] + d_state, gpu, encode=encode)
            g_mlp = gpu_seconds(mlp["op_counts"], mlp["bootstraps"], gpu, encode=encode)
            g_tok = gpu_seconds(tok_ops, a_boot_tok, gpu, encode=encode)
            g_pair = gpu_seconds(pair_ops, a_boot_pair, gpu, encode=encode)
            label = "with_weight_encoding" if encode else "weights_pre_encoded"
            by_ctx[label] = {
                "mamba_layer_s_incl_state_refresh": g_mamba,
                "mlp_layer_s": g_mlp,
                "attention_per_token_s": g_tok,
                "attention_per_pair_s": g_pair,
                "total_s_per_token": {str(L): n["mamba"] * g_mamba + n["mlp"] * g_mlp + n["attention"] * (g_tok + L * g_pair)
                                      for L in ATTENTION_CONTEXTS},
            }
        gpu_part = {
            "label": "MODELLED, not end-to-end GPU execution: CPU-run op counts x GPU per-primitive medians",
            "gpu_primitives": gpu,
            "method": "every primitive the CPU circuits ran (counted in the Go context and inside Lattigo's polynomial "
                      "evaluator) priced at the GPU's median time for that primitive at the post-bootstrap level, run "
                      "sequentially on one stream; Mamba state refresh = ssm_state_size bootstraps per layer per token; "
                      "the GPU bootstrap is HEonGPU's full-slot (2^15) regular bootstrap, the CPU circuits bootstrap "
                      "2^13-2^14 slots",
            **by_ctx,
        }
    depth = {k: blocks[k]["ckks"]["levels_consumed"] for k in ("mamba", "mlp", "attention")}
    total_depth = sum(n[k] * depth[k] for k in depth)
    usable = ck["max_level"] - 1
    return {
        "method": (
            "Measured on one Modal CPU container (see host). Mamba and MLP: mean measured eval time and bootstraps of the "
            "layers in the bootstrapped one-token stack (includes their refreshes and on-the-fly weight encoding). Mamba "
            "carried state: the step leaves the new SSM state (one ciphertext per state index n) below the levels the next "
            "token's state update needs, so each Mamba layer must refresh ssm_state_size ciphertexts per token; costed as "
            "that count times the mean measured bootstrap time, not executed. Attention: a decode step at context L costs "
            "the measured per-token projection and normalization time plus L times the measured per-pair score time, from "
            "the bootstrapped attention block (prefill of seq_len tokens, pairs run on the container's workers). "
            "Excluded: embedding lookup and final norm/LM head (client side), key generation, client encryption."
        ),
        "layer_counts": n,
        "measured_mean_bootstrap_s": t_boot,
        "mamba_step": mamba,
        "mamba_state_refresh_per_layer": state_refresh | {
            "note": f"denser packing would need ceil({d_inner}*{d_state}/32768)={math.ceil(d_inner * d_state / 32768)} "
                    "full-slot bootstraps instead; not measured",
        },
        "mlp": mlp,
        "attention": {
            "measured_seq_len": int(tokens),
            "per_token_project_and_finalize_s": a_tok,
            "per_pair_s": a_pair,
            "bootstraps_per_token": a_boot_tok,
            "bootstraps_per_pair": a_boot_pair,
        },
        "per_token_by_attention_context": per_context,
        "gpu_model": gpu_part,
        "levels": {
            "per_layer_depth_leveled_full16": depth,
            "total_depth_42_layers": total_depth,
            "usable_levels_per_refresh_boot16": usable,
            "sequential_refresh_lower_bound": math.ceil(total_depth / usable),
            "spec_claim_total_levels_medium": 612,
            "spec_claim_refreshes_per_token_medium": "56-62",
        },
    }


def _gpu_layer(block: dict[str, Any]) -> dict[str, Any]:
    """One block's measured GPU numbers from a GPU receipt entry (a per-block run or a stack layer)."""
    g = block["gpu"]
    online, fly = g["online"], g.get("on_the_fly")
    e = block["errors_vs_pytorch_student"]
    return {
        "block_name": block["block_name"],
        "layer_index": block["layer_index"],
        "online_s": online["eval_ms"] / 1000,
        "online_repeats_s": [ms / 1000 for ms in g.get("online_repeats", {}).get("eval_ms", [])],
        "on_the_fly_s": fly["eval_ms"] / 1000 if fly else None,
        "rotations": online["ops"]["rotations"],
        "ct_muls": online["ops"]["ct_muls"],
        "bootstraps": online["ops"]["bootstraps"],
        "bootstrap_s": online["ops"]["bootstrap_ms"] / 1000,
        "online_diagonal_encodes": online["ops"]["diagonal_encodes"],
        "levels": {"min_left": online["min_levels_left"], "output_left": online["output_levels_left"]},
        "phases": online["phases"],
        "max_abs_error": e["max_abs_error"],
        "relative_l2_error": e["relative_l2_error"],
        "passed": block["passed"],
    }


def summarize_gpu(configs: dict[str, dict[str, Any]], stacks: dict[str, dict[str, Any]], baseline: str) -> dict[str, Any]:
    """Per-layer-type H100 latency and bootstraps of each circuit config (a per-block GPU receipt with one Mamba, one
    MLP and one decode attention block), their 42-layer per-token sums, and the speedup of each config over
    ``baseline``."""
    out: dict[str, Any] = {}
    n = NEMOTRON_LAYER_COUNTS
    for label, receipt in configs.items():
        by_type = {b["block_type"]: b for b in receipt["blocks"]}
        missing = set(n) - set(by_type)
        if missing:
            raise SystemExit(f"config {label}: receipt has no {sorted(missing)} block")
        per = {kind: _gpu_layer(by_type[kind]) for kind in n}
        attn = per["attention"]["phases"]
        if not by_type["attention"]["dims"].get("decode"):
            raise SystemExit(f"config {label}: the attention block is not a decode step")
        state = _state_refresh(by_type)
        state_refresh_s = state["per_layer_per_token_s"]
        sums = {}
        for key in ("online_s", "on_the_fly_s"):
            sums[key] = None if any(per[k][key] is None for k in n) else sum(n[k] * per[k][key] for k in n)
        backend = receipt.get("backend", {})
        out[label] = {
            "preset": by_type["mlp"]["preset"],
            "bootstrapping": backend.get("preset", "regular(14)"),
            "corrected_sites": backend.get("corrected_sites", "all" if backend.get("precise_refresh", True) else "none"),
            "coefficients": by_type["mlp"]["coefficients"].get("path"),
            "mean_refresh_s": state["mean_refresh_s"],
            "norm": by_type["mlp"]["norm"],
            "per_layer": per,
            "attention_context_tokens": attn["context"],
            "all_passed": receipt["all_passed"],
            "sum_42_layers": {
                "label": "ARITHMETIC SUM of measured per-layer H100 latencies: 21 x Mamba + 17 x MLP + 4 x attention "
                         f"(decode at context {attn['context']}); not a measured 42-layer run",
                "online_s_per_token": sums["online_s"],
                "on_the_fly_s_per_token": sums["on_the_fly_s"],
                "bootstraps_per_token": sum(n[k] * per[k]["bootstraps"] for k in n),
                "mamba_state_refresh_s_per_token": n["mamba"] * state_refresh_s,
                "online_s_per_token_incl_state_refresh": sums["online_s"] + n["mamba"] * state_refresh_s,
                "bootstraps_per_token_incl_state_refresh": (sum(n[k] * per[k]["bootstraps"] for k in n)
                                                            + n["mamba"] * state["bootstraps_per_layer_per_token"]),
            },
            "mamba_state_refresh": state,
        }
    base = out[baseline]
    speedup = {
        label: {
            "online_s_per_token": c["sum_42_layers"]["online_s_per_token"],
            "speedup_vs_baseline": base["sum_42_layers"]["online_s_per_token"] / c["sum_42_layers"]["online_s_per_token"],
            "online_s_per_token_incl_state_refresh": c["sum_42_layers"]["online_s_per_token_incl_state_refresh"],
            "speedup_vs_baseline_incl_state_refresh": (base["sum_42_layers"]["online_s_per_token_incl_state_refresh"]
                                                       / c["sum_42_layers"]["online_s_per_token_incl_state_refresh"]),
            "mamba_rotations": c["per_layer"]["mamba"]["rotations"],
            "bootstraps_per_token": c["sum_42_layers"]["bootstraps_per_token"],
            "bootstraps_per_token_incl_state_refresh": c["sum_42_layers"]["bootstraps_per_token_incl_state_refresh"],
            "bootstrapping": c["bootstrapping"],
            "corrected_sites": c["corrected_sites"],
            "per_layer_online_s": {k: c["per_layer"][k]["online_s"] for k in n},
            "per_layer_bootstraps": {k: c["per_layer"][k]["bootstraps"] for k in n},
        }
        for label, c in out.items()
    }
    result = {"baseline": baseline, "layer_counts": n, "configs": out, "speedup_table": speedup}
    if stacks:
        result["measured_stacks"] = {
            label: {
                "label": "MEASURED: one encrypted token through consecutive layers, never decrypted between them",
                "layers_run": st["stack"]["layers_run"],
                "online_s": st["stack"]["online_total_s"],
                "on_the_fly_s": st["stack"].get("on_the_fly_total_s"),
                "bootstraps": st["stack"]["bootstraps"],
                "bootstrapping": st.get("backend", {}).get("preset", "regular(14)"),
                "corrected_sites": st.get("backend", {}).get("corrected_sites", "all"),
                "online_diagonal_encodes": sum(l["gpu"]["online"]["ops"]["diagonal_encodes"] for l in st["stack"]["layers"]),
                "final_layer_errors": {k: st["stack"]["layers"][-1]["errors_vs_pytorch_student"][k]
                                       for k in ("max_abs_error", "relative_l2_error")},
                "passed": st["stack"]["passed"],
                "per_layer": [_gpu_layer(layer) for layer in st["stack"]["layers"]],
            }
            for label, st in stacks.items()
        }
    return result


def _state_refresh(by_type: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per-token cost of refreshing one Mamba layer's carried SSM state, from a per-block GPU receipt.

    The state loses a level per step (its decay product) from the level a step leaves it at. The gated refresh is the
    last operation the state feeds and ran at G levels left on the measured step; a bootstrap at 0 levels left works
    (the P1c stack receipt holds one), so a refreshed state serves G + 1 steps. The refresh itself is measured when the
    receipt has it (every state ciphertext refreshed after the online eval), else derived as state ciphertexts x the
    mean measured refresh time. The 2026-12-09 summary used L - 1 steps (L = the state's levels), which ignored the
    levels the contraction, the gate and the refresh's own pre-scale take below the state."""
    mamba = by_type["mamba"]["gpu"]["online"]
    refreshes = [r for b in by_type.values() for r in b["gpu"]["online"]["refreshes"]]
    t_refresh = float(np.mean([r["ms"] for r in refreshes])) / 1000
    cts = mamba["phases"].get("ssm_state_ciphertexts", by_type["mamba"]["dims"]["ssm_state_size"])
    gated = next(r for r in mamba["refreshes"] if r["site"].endswith(":gated"))
    tokens = gated["levels_left_before"] + 1
    measured = mamba.get("state_refresh")
    derived_s = cts * t_refresh
    event_s = measured["ms"] / 1000 if measured else derived_s
    boots = measured["ops"]["bootstraps"] if measured else cts * (2 if refreshes[0]["corrected"] else 1)
    return {
        "mean_refresh_s": t_refresh,
        "state_ciphertexts": cts,
        "refresh_event_s": event_s,
        "refresh_event_source": "MEASURED on the GPU after the online eval" if measured else
                                "DERIVED: state ciphertexts x mean measured refresh time",
        "derived_refresh_event_s": derived_s,
        "bootstraps_per_event": boots,
        "state_levels_left_after_step": mamba["phases"]["ssm_state_levels_left"],
        "gated_refresh_levels_left_before": gated["levels_left_before"],
        "tokens_per_refresh": tokens,
        "per_layer_per_token_s": event_s / tokens,
        "bootstraps_per_layer_per_token": boots / tokens,
        "previous_rule_tokens_per_refresh": max(mamba["phases"]["ssm_state_levels_left"] - 1, 1),
    }


def _execution(profile: str, stack: bool) -> dict[str, Any]:
    booted = profile == "boot16"
    simulated = []
    if booted:
        simulated.append(
            "refresh range: before each bootstrap the verifier decrypts the ciphertext with the secret key to pick the "
            "power-of-two divisor 2^k >= 1.25 max|m| (receipt: max_refresh_log_range). The bootstrap itself is real; a "
            "deployment would use a calibrated constant k per site instead of this peek."
        )
    return {
        "scheme": f"CKKS, Lattigo v6.2.0, {'real bootstrapping (lazy: a ciphertext is bootstrapped when the next operation lacks levels, at most once per ciphertext)' if booted else 'leveled (no bootstrapping)'}",
        "encrypted": "block inputs, Mamba conv and SSM states" + ("; one token through consecutive layers, never decrypted between layers" if stack else ""),
        "plaintext": "weights and polynomial coefficients (server-side plaintext constants; encrypted weights are not modelled)",
        "simulated": simulated,
        "caveat": "keygen, evaluation and decryption run in one process; the evaluator decrypts nothing except as listed under simulated",
        "timing_note": "eval time includes on-the-fly plaintext encoding of every weight diagonal (a deployment pre-encodes them)",
    }


def _run_lattigo(args: argparse.Namespace, records: list[dict[str, Any]], decrypted_dir: Path, tag: str) -> dict[str, Any]:
    t0 = time.time()
    binary = args.work_dir / "ckks_verify"
    subprocess.run(["go", "build", "-o", str(binary), "."], cwd=_GO_DIR, check=True)
    build_s = time.time() - t0
    t0 = time.time()
    go_report_path = args.work_dir / f"go_report_{tag}.json"
    log_path = args.out_dir / f"verifier_{tag}.log"
    cmd = [
        str(binary),
        "--fixtures", ",".join(r["fixture"] for r in records),
        "--profile", args.profile,
        "--tol", str(args.tol),
        "--workers", str(args.workers),
        "--out", str(go_report_path),
        "--decrypted-dir", str(decrypted_dir),
        *(["--stack"] if args.stack else []),
    ]
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    go_s = time.time() - t0
    if proc.returncode != 0:
        print(log_path.read_text(), file=sys.stderr)
        raise SystemExit(f"ckks_verify failed with exit code {proc.returncode}; log at {log_path}")
    go_report = json.loads(go_report_path.read_text())
    receipt: dict[str, Any] = {
        "execution": _execution(args.profile, args.stack),
        "host": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cpu_model": _cpu_model(),
            "go_workers": go_report["workers"],
            "go_version": go_report["go_version"],
            "go_max_rss_bytes": go_report["max_rss_bytes"],
        },
        "timing_s": {"go_build": build_s, "ckks_verify": go_s},
    }
    if args.stack:
        receipt["stack"] = _stack_entry(records, go_report["stack"], decrypted_dir, args.tol)
        receipt["all_passed"] = receipt["stack"]["passed"]
        for layer in receipt["stack"]["layers"]:
            e = layer["errors_vs_pytorch_student"]
            print(f"stack {layer['block_name']}: max_abs={e['max_abs_error']:.3e} rel_l2={e['relative_l2_error']:.3e} "
                  f"eval={layer['eval_time_s']:.1f}s bootstraps={layer['bootstraps']}")
    else:
        go_blocks = {b["block_name"]: b for b in go_report["blocks"]}
        receipt["blocks"] = [_block_entry(r, go_blocks[r["block_name"]], decrypted_dir, args.tol) for r in records]
        receipt["all_passed"] = all(b["passed"] for b in receipt["blocks"])
        for b in receipt["blocks"]:
            e = b["errors_vs_pytorch_student"]
            print(
                f"{b['block_name']}: max_abs={e['max_abs_error']:.3e} rel_l2={e['relative_l2_error']:.3e} "
                f"levels={b['ckks']['levels_consumed']}/{b['ckks']['max_level']} bootstraps={b['ckks']['bootstraps']} "
                f"eval={b['timing_s']['eval']:.1f}s passed={b['passed']}"
            )
    return receipt


def _passed(errors: dict[str, float] | None, tol: float) -> bool:
    return errors is None or errors["max_abs_error"] < tol or errors["relative_l2_error"] < tol


def _variant_entries(layer: dict[str, Any], run: dict[str, Any], fixture: Path, stem: str, tol: float
                     ) -> list[dict[str, Any]]:
    """Errors and cost of the block under each further correction policy of the run (one online pass each)."""
    out = []
    for var in run.get("correction_variants", []):
        vl = next(l for l in var["layers"] if l["block_name"] == layer["block_name"])
        errors, state_errors, refreshed_errors = _layer_errors(fixture, Path(var["decrypted_dir"]), stem)
        state = vl.get("state_refresh")
        out.append({
            "policy": var["policy"],
            "eval_ms": vl["eval_ms"],
            "bootstraps": vl["ops"]["bootstraps"],
            "online_diagonal_encodes": vl["ops"]["diagonal_encodes"],
            "corrected_sites": [r["site"] for r in vl["refreshes"] if r["corrected"]],
            "output_levels_left": vl["output_levels_left"],
            "state_refresh": {k: state[k] for k in ("ms", "levels_left_before", "levels_left_after")} | {
                "bootstraps": state["ops"]["bootstraps"]} if state else None,
            "errors_vs_pytorch_student": errors, "ssm_state_errors_vs_pytorch_student": state_errors,
            "ssm_state_refreshed_errors_vs_pytorch_student": refreshed_errors,
            "passed": _passed(errors, tol) and _passed(state_errors, tol) and _passed(refreshed_errors, tol),
        })
    return out


def _gpu_entry(layer: dict[str, Any], run: dict[str, Any], *, with_run: bool) -> dict[str, Any]:
    """A block's GPU numbers; ``with_run`` adds its run's (a per-block run's own prime, setup and memory)."""
    keys = ("eval_ms", "ops", "refreshes", "min_levels_left", "output_levels_left", "phases", "state_refresh", "jit",
            "pool_peak_gib_so_far", "ranks")
    repeats = [next(l for l in rep["layers"] if l["block_name"] == layer["block_name"])
               for rep in run.get("online_repeats", [])]
    entry = {
        "online": {k: layer[k] for k in keys if k in layer},
        "online_repeats": {"eval_ms": [r["eval_ms"] for r in repeats],
                           "state_refresh_ms": [r["state_refresh_ms"] for r in repeats]},
    }
    return entry | (_run_info(run) if with_run else {})


def _run_info(run: dict[str, Any]) -> dict[str, Any]:
    return {k: run[k] for k in ("prime", "setup", "diagonal_footprint", "input_encrypt_ms", "decrypt_ms", "weights",
                                "memory") if k in run}


def _head_norm(h: np.ndarray, cfg: dict[str, Any], gain: np.ndarray) -> np.ndarray:
    """The circuit's polynomial final norm as the CKKS circuit evaluates it (rms_norm in ws5_gpu_verify.cpp): the
    Chebyshev series in the variance v = mean(h^2) + eps over [v_min, v_max], then newton_steps Newton steps."""
    v = float(np.mean(h * h)) + cfg["eps"]
    lo, hi = float(np.ravel(cfg["v_min"])[0]), float(np.ravel(cfg["v_max"])[0])
    y = float(np.polynomial.chebyshev.chebval((2 * v - lo - hi) / (hi - lo), cfg["cheb_coeffs"]))
    for _ in range(cfg["newton_steps"]):
        y *= 1.5 - 0.5 * v * y * y
    return h * y * gain


def _token_text(ids: list[int], head: dict[str, Any], model: str, revision: str | None) -> list[str | None]:
    known = {i: t for ref in head["references"].values() for i, t in zip(ref["ids"], ref["tokens"], strict=True)}
    if all(i in known for i in ids):
        return [known[i] for i in ids]
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(model, revision=revision)
        return [tok.decode([i]) for i in ids]
    except Exception:  # noqa: BLE001 (token text is a convenience; ids are the comparison)
        return [known.get(i) for i in ids]


def _next_token(head_path: Path, decrypted: np.ndarray, model: str, revision: str | None) -> dict[str, Any]:
    """Next-token logits of the decrypted last layer against the PyTorch chain's, through the circuit's final norm and
    lm_head in plaintext (the client's side of the split: it decrypts the last hidden state)."""
    head = json.loads(head_path.read_text())
    bin_path = head_path.with_name(head["weights_file"])
    w = _load_tensor(head, bin_path, "lm_head").astype(np.float64)
    gain = _load_tensor(head, bin_path, "norm_weight")
    hidden = _load_tensor(head, bin_path, "hidden")
    pytorch_logits = _load_tensor(head, bin_path, "logits")

    def logits(h: np.ndarray) -> np.ndarray:
        return w @ _head_norm(h, head["norm"], gain)

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max())
        return e / e.sum()

    ref, dec = logits(hidden), logits(decrypted)
    top_ref, top_dec = [int(i) for i in np.argsort(-ref)[:5]], [int(i) for i in np.argsort(-dec)[:5]]
    p, q = softmax(ref), softmax(dec)
    refs = head["references"]
    return {
        "method": "the circuit's polynomial final norm (Chebyshev series + Newton steps, as the CKKS circuit evaluates "
                  "it) and lm_head, in float64 on the client's decrypted layer-41 output and on the PyTorch chain's",
        "head_vs_pytorch_logits_max_abs": float(np.max(np.abs(ref - pytorch_logits))),
        "logits_errors": _errors(dec, ref),
        "top1": {"decrypted": top_dec[0], "pytorch_chain": top_ref[0], "agree": top_dec[0] == top_ref[0],
                 "decrypted_token": _token_text([top_dec[0]], head, model, revision)[0]},
        "top5": {"decrypted": top_dec, "pytorch_chain": top_ref, "same_order": top_dec == top_ref,
                 "overlap": len(set(top_dec) & set(top_ref)),
                 "decrypted_tokens": _token_text(top_dec, head, model, revision)},
        "top1_logit_margin_pytorch": float(np.sort(ref)[-1] - np.sort(ref)[-2]),
        "kl_pytorch_to_decrypted": float(np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300)))),
        "decrypted_top1_agrees_with": {k: top_dec[0] == v["ids"][0] for k, v in refs.items()},
        "decrypted_top5_vs": {k: {"same_order": top_dec == v["ids"][:5], "overlap": len(set(top_dec) & set(v["ids"][:5]))}
                              for k, v in refs.items()},
        "references_top10": refs,
    }


def _run_heongpu(args: argparse.Namespace, records: list[dict[str, Any]], decrypted_dir: Path, tag: str) -> dict[str, Any]:
    if args.gpu_binary is None:
        raise SystemExit("--backend heongpu needs --gpu-binary")
    report_path = args.work_dir / f"gpu_report_{tag}.json"
    log_path = args.out_dir / f"verifier_{tag}.log"
    corrections = args.correct_sites or ("all" if args.precise_refresh else "none")
    cmd = [str(args.gpu_binary), "--mode", "stack" if args.stack else "blocks",
           "--fixtures", ",".join(r["fixture"] for r in records), "--out", str(report_path),
           "--decrypted-dir", str(decrypted_dir), "--reserve-gb", str(args.reserve_gb), "--preset", args.boot_preset,
           "--correct-sites", corrections, "--online-repeats", str(args.online_repeats),
           *(["--cache-gb", str(args.cache_gb)] if args.cache_gb is not None else []),
           *(["--gpus", str(args.gpus)] if args.gpus else []), *args.verifier_args.split()]
    t0 = time.time()
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    run_s = time.time() - t0
    report = json.loads(report_path.read_text())
    if proc.returncode != 0 or not report.get("ok"):
        print(log_path.read_text(), file=sys.stderr)
        raise SystemExit(f"ws5_gpu_verify failed: {report.get('error')}; log at {log_path}")
    gpus = report.get("multi_gpu", {}).get("gpus", 1)
    receipt: dict[str, Any] = {
        "execution": {
            "scheme": f"CKKS, {report['backend'].get('library', 'HEonGPU')} (CUDA) automatic rescale, "
                      f"{args.boot_preset} bootstrapping, "
                      + ("all on one NVIDIA GPU" if gpus == 1 else
                         f"on {gpus} NVIDIA GPUs of one node: matvec giant steps, the Mamba scan, the SSM state "
                         "refresh and long Chebyshev series' subtrees split over them, everything else on GPU 0 (see "
                         "multi_gpu)"),
            "encrypted": "block inputs, Mamba conv and SSM states, the attention key/value cache"
                         + ("; one token through consecutive layers, never decrypted between layers" if args.stack else ""),
            "plaintext": "weights and polynomial coefficients (server-side plaintext constants; encrypted weights are not modelled)",
            "weights": "every weight matrix resident on the GPU in its fixture dtype (bf16 when exact), with per-slot "
                       "maps of its layout, packing and scales; a giant step's diagonals are gathered, encoded at the "
                       "baby steps' level (only its RNS limbs) and multiplied and summed with them in one fused pass "
                       "(ws5_jit.cu), unless setup pre-encoded them (--cache-gb). jit_check compares the diagonal "
                       "values, the encoded words and a fused giant step's words with HEonGPU's encoder and "
                       "multiply_plain + add",
            "refresh_placement": "fixed sites: every stack layer's residual input (after layer 0); the Mamba scan inputs "
                                 "(z gate | x | B,C stacked in slot tiles, one bootstrap with static decay; with "
                                 "poly_selective decay also dt, and dA in a second) and the gated product y z before the "
                                 "group norm; attention "
                                 "q | k | v stacked, one bootstrap per token; each tile scaled by 2^k >= 1.25 x the site's "
                                 "max |value| in the PyTorch student on this prompt (calibration); plus auto: sites, a "
                                 "Chebyshev argument (in [-1, 1] by calibration) short of levels. A precise refresh "
                                 "(corrected: true) bootstraps the first bootstrap's residual x 2^12 (by doubling) a "
                                 f"second time, at the sites the correction policy {corrections!r} names (kinds: the "
                                 "site's last ':' field; correction_variants: the same pass under other policies). A norm's input "
                                 "is refreshed first only if it lacks the levels for the whole soft norm (Chebyshev "
                                 "series, Newton steps) and the matvec after it",
            "phases": "prime: one untimed pass on the real token (Galois keys, matvec depths, the levels each carried "
                      "state is consumed at); setup (offline, per run): diagonals pre-encoded on the GPU, shallowest first, "
                      "within --cache-gb and the memory past --reserve-gb; online: timed passes on the real token "
                      "(online_repeats; the last one is recorded), whose decrypted outputs are compared. A pass first "
                      "encrypts every block's carried state (untimed: the server holds it from earlier tokens), then "
                      "runs the blocks back to back; a stack's online_total_s is one wall-clock interval over every "
                      "layer. online.ops.diagonal_encodes counts the diagonals encoded just in time. After the last "
                      "online pass, every Mamba layer's new SSM state gets a precise refresh, timed apart "
                      "(state_refresh); the refreshed state is decrypted and compared too. Small constants (gains, "
                      "masks, Chebyshev coefficients, biases) are built once per block; each device encodes one the "
                      "first time it meets it at a level and keeps the plaintext (constants; a uniform one is a scalar "
                      "product), so with --cold-first 1 the first online pass encodes them as a first token would and "
                      "later passes reuse them",
            "simulated": [],
            "caveat": "keygen, evaluation and decryption run in one process; nothing is decrypted before the end",
            "pass_rule": "a block passes when its output (and its new and refreshed SSM state) has max_abs_error < "
                         "tol or relative_l2_error < tol",
            "variant_timing": "a correction variant reuses the diagonals encoded at the first policy's depths; where it "
                              "moves a matvec to another depth it encodes that matrix online "
                              "(online_diagonal_encodes > 0), so compare its errors, not its time",
        },
        "backend": report["backend"],
        **({"multi_gpu": report["multi_gpu"]} if "multi_gpu" in report else {}),
        "self_check": report["self_check"],
        "jit_check": report.get("jit_check"),
        "memory_after_keygen": report.get("memory_after_keygen"),
        "host": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "cpu_model": _cpu_model()},
        "timing_s": {"keygen": report["keygen_ms"] / 1000, "gpu_verify": run_s},
    }
    entries = []
    for run in report["runs"]:
        for layer in run["online"]["layers"]:
            entries.append((layer, run))
    blocks = []
    for record, (layer, run) in zip(records, entries, strict=True):
        fixture = json.loads(Path(record["fixture"]).read_text())
        stem = f"stack_{layer['block_name']}" if args.stack else layer["block_name"]
        errors, state_errors, refreshed_errors = _layer_errors(Path(record["fixture"]), decrypted_dir, stem)
        blocks.append({
            "block_name": layer["block_name"], "layer_index": fixture["layer_index"], "block_type": fixture["block_type"],
            "mode": layer["mode"], "preset": fixture["preset"], "norm": {k: fixture["norm"][k] for k in ("deg", "newton_steps")},
            "dims": _dims(fixture) | ({"decode": fixture["decode"]} if "decode" in fixture else {}),
            "input": {k: record[k] for k in ("input_source", "prompt_tokens", "token_index", "prefix_tokens", "input_max_abs",
                                             "reference_output_max_abs", "decode_row_fit", "exact_op_refit") if k in record},
            **({} if args.stack else {"coefficients": record["coefficients"]}),
            "pytorch_domain_telemetry": record["pytorch_domain_telemetry"],
            "gpu": _gpu_entry(layer, run, with_run=not args.stack),
            "latency_s": {"online": layer["eval_ms"] / 1000},
            "errors_vs_pytorch_student": errors, "ssm_state_errors_vs_pytorch_student": state_errors,
            "ssm_state_refreshed_errors_vs_pytorch_student": refreshed_errors,
            "fixture_sha256": _fixture_sha(Path(record["fixture"])), "tolerance": args.tol,
            "passed": _passed(errors, args.tol) and _passed(state_errors, args.tol) and _passed(refreshed_errors, args.tol),
            "correction_variants": _variant_entries(layer, run, Path(record["fixture"]), stem, args.tol),
        })
    for b in blocks:
        e = b["errors_vs_pytorch_student"]
        print(f"gpu {b['block_name']}: max_abs={e['max_abs_error']:.3e} rel_l2={e['relative_l2_error']:.3e} "
              f"online={b['latency_s']['online']:.2f}s bootstraps={b['gpu']['online']['ops']['bootstraps']} "
              f"jit_encodes={b['gpu']['online']['ops']['diagonal_encodes']} passed={b['passed']}")
        for v in b["correction_variants"]:
            ve = v["errors_vs_pytorch_student"]
            print(f"    [{v['policy']}] max_abs={ve['max_abs_error']:.3e} rel_l2={ve['relative_l2_error']:.3e} "
                  f"eval={v['eval_ms'] / 1000:.2f}s bootstraps={v['bootstraps']} passed={v['passed']}")
    if args.stack:
        run = report["runs"][0]
        refresh = [b["gpu"]["online"]["state_refresh"] for b in blocks if "state_refresh" in b["gpu"]["online"]]
        receipt["stack"] = {
            "layers_run": [b["layer_index"] for b in blocks], "coefficients": records[0]["coefficients"],
            "online_total_s": run["online"]["total_ms"] / 1000,
            "online_repeats_total_s": [r["total_ms"] / 1000 for r in run["online_repeats"]],
            "online_repeats": [{k: v for k, v in r.items() if k != "layers"} for r in run["online_repeats"]],
            "constants": run.get("constants"),
            "encrypt_state_s": run["online"]["encrypt_state_ms"] / 1000,
            "bootstraps": sum(b["gpu"]["online"]["ops"]["bootstraps"] for b in blocks),
            "online_diagonal_encodes": sum(b["gpu"]["online"]["ops"]["diagonal_encodes"] for b in blocks),
            "state_refresh": {"layers": len(refresh), "total_s": sum(r["ms"] for r in refresh) / 1000,
                              "bootstraps": sum(r["ops"]["bootstraps"] for r in refresh)},
            "run": _run_info(run),
            "layers": blocks,
            "tolerance_final_layer": args.tol, "passed": blocks[-1]["passed"],
            "layers_passed": sum(b["passed"] for b in blocks),
        }
        head = (args.fixtures_from or args.work_dir / f"fixtures_{tag}") / "head.json"
        if head.exists():
            final = np.fromfile(decrypted_dir / f"stack_{blocks[-1]['block_name']}.output.f64", dtype="<f8")
            receipt["stack"]["next_token"] = _next_token(head, final, args.model, args.revision or None)
            nt = receipt["stack"]["next_token"]
            print(f"next token: decrypted {nt['top1']['decrypted']} ({nt['top1']['decrypted_token']!r}) vs PyTorch "
                  f"{nt['top1']['pytorch_chain']}: agree={nt['top1']['agree']} top5 overlap={nt['top5']['overlap']}")
        receipt["all_passed"] = receipt["stack"]["passed"]
    else:
        receipt["blocks"] = blocks
        receipt["all_passed"] = all(b["passed"] for b in blocks)
    return receipt


def _fixture_sha(path: Path) -> str:
    """SHA-256 over the fixture manifest and its weights file."""
    h = hashlib.sha256(path.read_bytes())
    h.update(path.with_name(json.loads(path.read_text())["weights_file"]).read_bytes())
    return h.hexdigest()


def _export(args: argparse.Namespace, fixtures_dir: Path) -> list[dict[str, Any]]:
    """Export the fixtures and write their provenance records next to them (``--fixtures-from`` reads them)."""
    from competition.fhe_nemotron.export_ckks_blocks import export_blocks  # noqa: PLC0415 (torch)

    records = export_blocks(
        out_dir=fixtures_dir,
        layers=[int(v) for v in args.layers.split(",") if v.strip()],
        model_id=args.model,
        revision=args.revision or None,
        fhe_config=args.fhe_config,
        preset=args.preset,
        prompt=args.prompt,
        attn_seq_len=args.attn_seq_len,
        attn_decode=args.attn_decode,
        tiny=args.tiny,
        stack=args.stack,
        exact_op_deg=args.exact_op_deg,
        compact_weights=args.compact_weights,
        student_context=args.student_context,
        prompt_tokens=args.prompt_tokens,
    )
    (fixtures_dir / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    return records


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "extrapolate":
        ex = argparse.ArgumentParser(description="42-layer per-token cost from receipts")
        ex.add_argument("cmd")
        ex.add_argument("--stack", type=Path, required=True, help="bootstrapped stack receipt")
        ex.add_argument("--attention", type=Path, required=True, help="bootstrapped attention block receipt")
        ex.add_argument("--leveled", type=Path, required=True, help="leveled per-block receipt (depths)")
        ex.add_argument("--gpu", type=Path, default=None, help="GPU primitive benchmark JSON")
        ex.add_argument("--out", type=Path, required=True)
        a = ex.parse_args()
        load = lambda p: json.loads(p.read_text())  # noqa: E731
        result = extrapolate(load(a.stack), load(a.attention), load(a.leveled), load(a.gpu) if a.gpu else None)
        inputs = [p for p in (a.stack, a.attention, a.leveled, a.gpu) if p]
        result["inputs"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        a.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["per_token_by_attention_context"], indent=1))
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "summarize-gpu":
        ex = argparse.ArgumentParser(description="per-layer H100 latency per circuit config, 42-layer sums, speedups")
        ex.add_argument("cmd")
        ex.add_argument("--config", action="append", required=True, metavar="LABEL=RECEIPT",
                        help="a per-block GPU receipt with Mamba, MLP and decode attention blocks; repeat per config")
        ex.add_argument("--baseline", required=True, help="the LABEL the speedups are relative to")
        ex.add_argument("--stack", action="append", default=[], metavar="LABEL=RECEIPT",
                        help="GPU stack receipt (a measured multi-layer run); repeat per config")
        ex.add_argument("--commit", action="append", default=[], metavar="LABEL=SHA",
                        help="the code commit or model revision a config's receipts came from, recorded in progression order")
        ex.add_argument("--out", type=Path, required=True)
        a = ex.parse_args()
        paths = {label: Path(path) for label, path in (c.split("=", 1) for c in a.config)}
        stack_paths = {label: Path(path) for label, path in (c.split("=", 1) for c in a.stack)}
        result = summarize_gpu({k: json.loads(p.read_text()) for k, p in paths.items()},
                               {k: json.loads(p.read_text()) for k, p in stack_paths.items()}, a.baseline)
        inputs = [*paths.values(), *stack_paths.values()]
        result["inputs"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        commits = dict(c.split("=", 1) for c in a.commit)
        result["progression"] = [
            {"label": label, "commit": commits.get(label), **{k: row[k] for k in (
                "online_s_per_token", "online_s_per_token_incl_state_refresh", "speedup_vs_baseline_incl_state_refresh",
                "bootstraps_per_token_incl_state_refresh", "per_layer_online_s")},
             "all_passed": result["configs"][label]["all_passed"],
             "measured_stack": {k: result.get("measured_stacks", {}).get(label, {}).get(k)
                           for k in ("online_s", "final_layer_errors", "passed")}}
            for label, row in result["speedup_table"].items()
        ]
        a.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["speedup_table"], indent=1))
        return 0
    # The receipt summaries above are JSON arithmetic; only exporting and evaluating need torch.
    from competition.fhe_nemotron.export_ckks_blocks import DEFAULT_PROMPT  # noqa: PLC0415
    from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", default="0,1,12")
    parser.add_argument("--work-dir", type=Path, required=True, help="fixtures, binary and decrypted outputs (large; keep out of git)")
    parser.add_argument("--out-dir", type=Path, default=_PKG / "results" / "ckks")
    parser.add_argument("--tag", default=None, help="receipt name suffix; defaults to <real|tiny>[-stack]-<profile>")
    parser.add_argument("--profile", default="full16", choices=["fast14", "fast15", "full16", "boot16"])
    parser.add_argument("--stack", action="store_true", help="push one encrypted token through layers 0..k-1")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--fhe-config", type=Path, default=None)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--exact-op-deg", type=int, default=127,
                        help="with --fhe-config: highest Chebyshev degree for the activations the circuit holds exact")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-tokens", type=int, default=None, help="keep the prompt's first N tokens")
    parser.add_argument("--attn-seq-len", type=int, default=8)
    parser.add_argument("--attn-decode", action="store_true", help="attention: last prompt token against a key/value cache")
    parser.add_argument("--reserve-gb", type=float, default=12.0,
                        help="heongpu: GPU memory left free when pre-encoding weight diagonals")
    parser.add_argument("--precise-refresh", type=int, default=1, choices=[0, 1],
                        help="heongpu: correct each bootstrap with a second bootstrap of its residual (scaled by doubling, no level)")
    parser.add_argument("--correct-sites", default=None,
                        help="heongpu: correction policies separated by ';' (overrides --precise-refresh): comma lists of "
                             "all, none, site kinds and -kinds; the first is recorded, each further one runs one more "
                             "online pass (correction_variants)")
    parser.add_argument("--boot-preset", default="regular", choices=["regular", "slim"],
                        help="heongpu: bootstrapping preset (slim: SlotToCoeff first, real slots only)")
    parser.add_argument("--online-repeats", type=int, default=1,
                        help="heongpu: timed online passes; the last one is recorded and decrypted, all are timed")
    parser.add_argument("--verifier-args", default="", help="more ws5_gpu_verify flags, passed through")
    parser.add_argument("--gpus", type=int, default=None,
                        help="heongpu backend (Cheddar build): GPUs of the node to split matvecs, the Mamba scan and "
                             "the state refresh over")
    parser.add_argument("--cache-gb", type=float, default=None,
                        help="heongpu: cap on pre-encoded diagonals in GiB (0: every diagonal encoded just in time)")
    parser.add_argument("--compact-weights", action="store_true",
                        help="export weight matrices in their narrowest exact dtype (the heongpu backend reads them)")
    parser.add_argument("--student-context", action="store_true",
                        help="stack: earlier tokens' hidden states from the --fhe-config circuit's own student")
    parser.add_argument("--export-only", action="store_true",
                        help="write the fixtures and a summary of the PyTorch reference, run no CKKS")
    parser.add_argument("--fixtures-from", type=Path, default=None,
                        help="evaluate the fixtures an --export-only run wrote to this directory instead of exporting")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--backend", default="lattigo", choices=["lattigo", "heongpu"],
                        help="lattigo: Go ckks_verify on CPU; heongpu: gpu/ws5_gpu_verify on an NVIDIA GPU")
    parser.add_argument("--gpu-binary", type=Path, default=None, help="ws5_gpu_verify executable (heongpu backend)")
    args = parser.parse_args()

    if args.backend == "lattigo" and not args.export_only and (args.attn_decode or args.fhe_config):
        raise SystemExit("ckks_verify (lattigo) evaluates prefill attention and plain Chebyshev norms only")
    if args.backend == "lattigo" and not args.export_only and args.compact_weights:
        raise SystemExit("ckks_verify (lattigo) reads float64 fixtures only; drop --compact-weights")
    backend = args.profile if args.backend == "lattigo" else "gpu"
    tag = args.tag or f"{'tiny' if args.tiny else 'real'}{'-stack' if args.stack else ''}-{backend}"
    fixtures_dir = args.work_dir / f"fixtures_{tag}"
    decrypted_dir = args.work_dir / f"decrypted_{tag}"
    decrypted_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    t0 = time.time()
    if args.fixtures_from is not None:
        records = json.loads((args.fixtures_from / "records.json").read_text())
        if any(Path(r["fixture"]).parent != args.fixtures_from for r in records):
            raise SystemExit(f"{args.fixtures_from}/records.json names fixtures outside that directory")
    else:
        records = _export(args, fixtures_dir)
    export_s = time.time() - t0
    if args.export_only:
        summary = [{k: r[k] for k in ("block_name", "block_type", "input_max_abs", "reference_output_max_abs",
                                      "pytorch_domain_telemetry", "coefficients", "decode_row_fit") if k in r}
                   for r in records]
        (args.out_dir / f"export_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=1))
        return 0 if all(math.isfinite(r["reference_output_max_abs"]) for r in records) else 1

    common = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "git": _git_state(),
        "model": {"id": args.model if not args.tiny else "tiny random NemotronH", "revision": args.revision if not args.tiny else None},
        "comparison": "decrypted CKKS output vs the PyTorch polynomial student (alpha=1, eval mode, fp32) on the same input, compared in float64",
        "tolerance_max_abs": args.tol,
    }
    if args.backend == "heongpu":
        receipt = common | _run_heongpu(args, records, decrypted_dir, tag)
    else:
        receipt = common | _run_lattigo(args, records, decrypted_dir, tag)
    receipt["timing_s"] = {"export": export_s, **receipt.get("timing_s", {}), "total": time.time() - started}
    receipt_path = args.out_dir / f"receipt_{tag}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"receipt: {receipt_path}")
    return 0 if receipt["all_passed"] else 1


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


if __name__ == "__main__":
    raise SystemExit(main())
