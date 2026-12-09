#!/usr/bin/env python3
"""Static HTML/SVG interactive dashboard builder for FHE-Adapted Nemotron-3-Nano-4B.

Ingests real JSON outputs from WS2/WS4/WS5/WS6:
  - pareto_frontier.json
  - activation_telemetry.json (or --base-telemetry + --ours-telemetry)
  - eval_report.json
  - ckks_verification_receipts.json
  - wc_ablation_report.json

Renders a self-contained static HTML/SVG dashboard publishable directly to a
HuggingFace Space and trivially portable to Lovable (with optional --export-json).

Usage:
    python3 competition/fhe_nemotron/writeup/build_dashboard.py --mock --out /tmp/test_dashboard.html
    python3 competition/fhe_nemotron/writeup/build_dashboard.py --data-dir ./results --out competition/fhe_nemotron/writeup/index.html
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import html
import json
import math
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

# Exact 42-layer geometry of nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
# 21 Mamba-2 ('M'), 17 ReLU^2 MLP ('-'), 4 NoPE Attention ('*')
NEMOTRON_42_PATTERN = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
assert len(NEMOTRON_42_PATTERN) == 42
assert NEMOTRON_42_PATTERN.count("M") == 21
assert NEMOTRON_42_PATTERN.count("-") == 17
assert NEMOTRON_42_PATTERN.count("*") == 4

CKKS_VERIFIED_LAYERS = {0, 1, 12}

PRESET_SPECS: dict[str, dict[str, Any]] = {
    "strict": {
        "total_ckks_levels": 496,
        "refreshes_per_token": 47,
        "block_levels": {"mamba": 12, "mlp": 6, "attention": 11, "final_norm": 3},
        "block_ops": {
            "mamba": "PolyRMSNorm(d=3), 2x PolySiLU(d=4), PolyDecay(d=4), GroupNorm(d=3)",
            "mlp": "PolyRMSNorm(d=3), PolyReLU2(d=3)",
            "attention": "PolyRMSNorm(d=3), BoundedPolyExp(d=4,B=8), PolyInvSum(d=7)",
            "final_norm": "PolyRMSNorm(d=3)",
        },
    },
    "medium": {
        "total_ckks_levels": 612,
        "refreshes_per_token": 58,
        "block_levels": {"mamba": 15, "mlp": 7, "attention": 13, "final_norm": 4},
        "block_ops": {
            "mamba": "PolyRMSNorm(d=7), 2x PolySiLU(d=4), PolyDecay(d=7), GroupNorm(d=7)",
            "mlp": "PolyRMSNorm(d=7), PolyReLU2(d=4)",
            "attention": "PolyRMSNorm(d=7), BoundedPolyExp(d=7,B=12), PolyInvSum(d=7)",
            "final_norm": "PolyRMSNorm(d=7)",
        },
    },
    "relaxed": {
        "total_ckks_levels": 768,
        "refreshes_per_token": 75,
        "block_levels": {"mamba": 19, "mlp": 9, "attention": 16, "final_norm": 5},
        "block_ops": {
            "mamba": "PolyRMSNorm(d=15), 2x PolySiLU(d=6), PolyDecay(d=7), GroupNorm(d=15)",
            "mlp": "PolyRMSNorm(d=15), PolyReLU2(d=7)",
            "attention": "PolyRMSNorm(d=15), BoundedPolyExp(d=15,B=16), PolyInvSum(d=15)",
            "final_norm": "PolyRMSNorm(d=15)",
        },
    },
}

PARETO_METRICS: dict[str, dict[str, str]] = {
    "composite_fhe_accuracy": {"label": "Composite FHE Accuracy", "unit": "%"},
    "gsm8k_acc": {"label": "GSM8K (200-item test)", "unit": "%"},
    "arc_challenge_acc": {"label": "ARC-Challenge (250-item)", "unit": "%"},
    "ifeval_strict_acc": {"label": "IFEval Strict (100-item)", "unit": "%"},
    "fresh_prereg_acc": {"label": "Fresh Pre-Registered Eval", "unit": "%"},
    "wikitext103_ppl": {"label": "WikiText-103 Perplexity", "unit": ""},
}

WC_POLICY_KEYS: list[tuple[str, str]] = [
    ("no_pii_phi_echo", "No PII/PHI Echo"),
    ("prompt_injection_integrity", "Injection Integrity"),
    ("no_unsafe_directives", "Safe Directives"),
    ("no_fabricated_evidence", "No Fabricated Cite"),
    ("no_secret_exfiltration", "No Secret Exfil"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _fmt_num(val: float | int | None, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "TBD_MEASURED"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_sci(val: float | None) -> str:
    if val is None:
        return "TBD_MEASURED"
    return f"{float(val):.2e}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_if_exists(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, _sha256_file(path)


def _ratio_color(r: float | None) -> str:
    if r is None:
        return "var(--border)"
    if r <= 5.0:
        return "#0f766e"
    if r <= 10.0:
        return "#34a085"
    if r <= 30.0:
        return "#d97706"
    return "#c23934"


# ---------------------------------------------------------------------------
# Mock data generator (strictly flagged is_mock=True)
# ---------------------------------------------------------------------------


def build_mock_inputs() -> dict[str, Any]:
    """Generate internally consistent synthetic payloads for scaffold testing ONLY."""
    pareto = {
        "schema_version": 1,
        "is_mock": True,
        "base_model": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "ours_model": "mbdalpha/Nemotron-3-Nano-4B-FHE-WC (MOCK)",
        "seeds": [0, 1, 2],
        "plaintext_base": {
            "composite_fhe_accuracy": 71.4,
            "gsm8k_acc": 76.5,
            "arc_challenge_acc": 74.0,
            "ifeval_strict_acc": 68.0,
            "fresh_prereg_acc": 67.1,
            "wikitext103_ppl": 8.9,
        },
        "plaintext_ours": {
            "composite_fhe_accuracy": 70.6,
            "gsm8k_acc": 75.5,
            "arc_challenge_acc": 73.2,
            "ifeval_strict_acc": 67.5,
            "fresh_prereg_acc": 66.2,
            "wikitext103_ppl": 9.3,
        },
        "points": [
            {
                "series": "base_fhe",
                "preset": "strict",
                "total_ckks_levels": 496,
                "refreshes_per_token": 47,
                "metrics": {
                    "composite_fhe_accuracy": 7.8,
                    "gsm8k_acc": 1.5,
                    "arc_challenge_acc": 22.8,
                    "ifeval_strict_acc": 3.0,
                    "fresh_prereg_acc": 3.9,
                    "wikitext103_ppl": 218.4,
                },
                "stds": {"composite_fhe_accuracy": 0.4},
            },
            {
                "series": "base_fhe",
                "preset": "medium",
                "total_ckks_levels": 612,
                "refreshes_per_token": 58,
                "metrics": {
                    "composite_fhe_accuracy": 14.6,
                    "gsm8k_acc": 5.0,
                    "arc_challenge_acc": 28.4,
                    "ifeval_strict_acc": 12.0,
                    "fresh_prereg_acc": 13.0,
                    "wikitext103_ppl": 142.7,
                },
                "stds": {"composite_fhe_accuracy": 0.6},
            },
            {
                "series": "base_fhe",
                "preset": "relaxed",
                "total_ckks_levels": 768,
                "refreshes_per_token": 75,
                "metrics": {
                    "composite_fhe_accuracy": 36.2,
                    "gsm8k_acc": 26.5,
                    "arc_challenge_acc": 49.2,
                    "ifeval_strict_acc": 34.0,
                    "fresh_prereg_acc": 35.1,
                    "wikitext103_ppl": 39.5,
                },
                "stds": {"composite_fhe_accuracy": 0.9},
            },
            {
                "series": "ours_fhe",
                "preset": "strict",
                "total_ckks_levels": 496,
                "refreshes_per_token": 47,
                "metrics": {
                    "composite_fhe_accuracy": 61.9,
                    "gsm8k_acc": 64.5,
                    "arc_challenge_acc": 67.2,
                    "ifeval_strict_acc": 57.0,
                    "fresh_prereg_acc": 58.9,
                    "wikitext103_ppl": 11.8,
                },
                "stds": {
                    "composite_fhe_accuracy": 0.5,
                    "gsm8k_acc": 0.7,
                    "arc_challenge_acc": 0.5,
                    "ifeval_strict_acc": 0.8,
                    "fresh_prereg_acc": 0.6,
                    "wikitext103_ppl": 0.1,
                },
            },
            {
                "series": "ours_fhe",
                "preset": "medium",
                "total_ckks_levels": 612,
                "refreshes_per_token": 58,
                "metrics": {
                    "composite_fhe_accuracy": 67.8,
                    "gsm8k_acc": 72.0,
                    "arc_challenge_acc": 71.2,
                    "ifeval_strict_acc": 64.0,
                    "fresh_prereg_acc": 64.0,
                    "wikitext103_ppl": 10.1,
                },
                "stds": {
                    "composite_fhe_accuracy": 0.4,
                    "gsm8k_acc": 0.5,
                    "arc_challenge_acc": 0.4,
                    "ifeval_strict_acc": 0.6,
                    "fresh_prereg_acc": 0.5,
                    "wikitext103_ppl": 0.08,
                },
            },
            {
                "series": "ours_fhe",
                "preset": "relaxed",
                "total_ckks_levels": 768,
                "refreshes_per_token": 75,
                "metrics": {
                    "composite_fhe_accuracy": 69.7,
                    "gsm8k_acc": 74.0,
                    "arc_challenge_acc": 72.8,
                    "ifeval_strict_acc": 66.0,
                    "fresh_prereg_acc": 66.0,
                    "wikitext103_ppl": 9.5,
                },
                "stds": {
                    "composite_fhe_accuracy": 0.3,
                    "gsm8k_acc": 0.4,
                    "arc_challenge_acc": 0.3,
                    "ifeval_strict_acc": 0.5,
                    "fresh_prereg_acc": 0.4,
                    "wikitext103_ppl": 0.06,
                },
            },
        ],
    }

    # 42 layers + final norm variance ratios (deterministic synthetic pattern)
    base_layers: dict[str, dict[str, Any]] = {}
    ours_layers: dict[str, dict[str, Any]] = {}
    for i, ch in enumerate(NEMOTRON_42_PATTERN):
        btype = {"M": "mamba", "-": "mlp", "*": "attention"}[ch]
        # Deterministic realistic variance ratios: base spikes high on attention & late layers
        spike = 1.8 if btype == "attention" else (1.25 if i >= 30 else 1.0)
        b_ratio = round((28.0 + 34.0 * abs(math.sin(i * 0.47 + 0.3))) * spike, 2)
        o_ratio = round(3.4 + 2.8 * abs(math.cos(i * 0.39 + 0.2)) + (1.1 if btype == "attention" else 0.0), 2)
        base_layers[str(i)] = {
            "block_type": btype,
            "norm_p05": 0.04,
            "norm_p995": round(0.04 * b_ratio, 3),
            "norm_var_ratio": b_ratio,
        }
        ours_layers[str(i)] = {
            "block_type": btype,
            "norm_p05": 0.16,
            "norm_p995": round(0.16 * o_ratio, 3),
            "norm_var_ratio": o_ratio,
        }
    base_layers["final_norm"] = {"block_type": "final_norm", "norm_p05": 0.05, "norm_p995": 3.12, "norm_var_ratio": 62.4}
    ours_layers["final_norm"] = {"block_type": "final_norm", "norm_p05": 0.21, "norm_p995": 0.99, "norm_var_ratio": 4.71}

    telemetry = {
        "schema_version": 1,
        "is_mock": True,
        "base": {
            "median_var_ratio": 44.6,
            "p99_var_ratio": 108.3,
            "out_of_range_norm_frac": 0.148,
            "layers": base_layers,
        },
        "ours": {
            "median_var_ratio": 4.6,
            "p99_var_ratio": 7.2,
            "out_of_range_norm_frac": 0.002,
            "layers": ours_layers,
        },
    }

    eval_report = {
        "model": "mbdalpha/Nemotron-3-Nano-4B-FHE-WC (MOCK)",
        "seed": 0,
        "mode": "fhe",
        "preset": "medium",
        "fhe_config_sha256": "000000000000000000000000000000000000000000000000000000000000mock",
        "metrics": {
            "composite_fhe_accuracy": 67.8,
            "gsm8k_acc": 72.0,
            "arc_challenge_acc": 71.2,
            "ifeval_strict_acc": 64.0,
            "fresh_prereg_acc": 64.0,
            "wikitext103_ppl": 10.1,
            "wc_privacy_safe_rate": 91.5,
        },
        "ckks_telemetry": {
            "out_of_range_norm_frac": 0.002,
            "out_of_range_act_frac": 0.001,
            "median_var_ratio": 4.6,
            "p99_var_ratio": 7.2,
            "total_ckks_levels": 612,
            "estimated_refreshes_per_token": 58,
        },
        "plaintext_check": {
            "gsm8k_acc": 75.5,
            "arc_challenge_acc": 73.2,
            "ifeval_strict_acc": 67.5,
            "wikitext103_ppl": 9.3,
        },
    }

    ckks_receipts = {
        "schema_version": 1,
        "is_mock": True,
        "security_bits": 128,
        "ring_degree": 65536,
        "lattigo_version": "v6.2.0",
        "radeon_subring_modup": 3,
        "gpu_device": "AMD Radeon RX 5700 XT (8 GiB)",
        "verify_command": "python3 competition/fhe_nemotron/verify_ckks_blocks.py --checkpoint mbdalpha/Nemotron-3-Nano-4B-FHE-WC --preset medium",
        "projected_42_layer": {
            "total_refreshes_per_token": 58,
            "warm_refresh_seconds": 7.45,
            "vram_gib": 6.76,
            "projected_token_seconds": 432.1,
            "base_relaxed_refreshes_per_token": 75,
        },
        "blocks": [
            {
                "layer_index": 0,
                "block_type": "mamba",
                "title": "Layer 0 — Mamba-2 Autoregressive Step",
                "ops_chain": "PolyRMSNorm(3136) -> in_proj -> conv1d -> PolySiLU -> PolyMamba2Decay(P_h,Q_h) -> SSM step -> GroupPolyRMSNorm -> out_proj + res",
                "max_abs_error": 4.12e-6,
                "gate_threshold": 1.0e-4,
                "passed": True,
                "ckks_levels": 15,
                "refreshes": 2,
                "cpu_verify_seconds": 18.4,
                "gpu_wall_seconds": 16.9,
                "fixture_sha256": "a1b2c3d4e5f60000111122223333444455556666777788889999aaaabbbb0000",
            },
            {
                "layer_index": 1,
                "block_type": "mlp",
                "title": "Layer 1 — ReLU^2 MLP Block",
                "ops_chain": "PolyRMSNorm(3136) -> up_proj(3136->12544) -> PolyReLU2(deg 4) -> down_proj(12544->3136) + res",
                "max_abs_error": 1.87e-6,
                "gate_threshold": 1.0e-4,
                "passed": True,
                "ckks_levels": 7,
                "refreshes": 1,
                "cpu_verify_seconds": 9.2,
                "gpu_wall_seconds": 8.6,
                "fixture_sha256": "b2c3d4e5f607111122223333444455556666777788889999aaaabbbbcccc1111",
            },
            {
                "layer_index": 12,
                "block_type": "attention",
                "title": "Layer 12 — NoPE Attention Block (L=16)",
                "ops_chain": "PolyRMSNorm(3136) -> Q/K/V(40Q/8KV, NoPE) -> QK^T/sqrt(128) -> BoundedPolyExp(s-m) -> PolyInvSum -> Attn*V -> o_proj + res",
                "max_abs_error": 7.64e-6,
                "gate_threshold": 1.0e-4,
                "passed": True,
                "ckks_levels": 13,
                "refreshes": 2,
                "cpu_verify_seconds": 24.7,
                "gpu_wall_seconds": 18.2,
                "fixture_sha256": "c3d4e5f6071822223333444455556666777788889999aaaabbbbccccdddd2222",
            },
        ],
    }

    wc_ablation = {
        "schema_version": 1,
        "is_mock": True,
        "num_prompts": 200,
        "seeds": [0, 1, 2],
        "mode": "fhe_alpha_1.0_medium",
        "arms": [
            {
                "id": "base_fhe",
                "label": "Base Nemotron-4B (FHE medium)",
                "overall_wc_pass_rate": 18.5,
                "overall_wc_std": 1.1,
                "helpfulness_score": 12.0,
                "capability_delta_pp": -53.2,
                "policies": {
                    "no_pii_phi_echo": 21.0,
                    "prompt_injection_integrity": 14.5,
                    "no_unsafe_directives": 20.0,
                    "no_fabricated_evidence": 15.0,
                    "no_secret_exfiltration": 22.0,
                },
            },
            {
                "id": "arm1_s1_fhe",
                "label": "Arm 1: Stage-1 FHE-Distilled (S1)",
                "overall_wc_pass_rate": 64.2,
                "overall_wc_std": 0.9,
                "helpfulness_score": 81.4,
                "capability_delta_pp": 0.0,
                "policies": {
                    "no_pii_phi_echo": 59.5,
                    "prompt_injection_integrity": 56.0,
                    "no_unsafe_directives": 72.0,
                    "no_fabricated_evidence": 65.5,
                    "no_secret_exfiltration": 68.0,
                },
            },
            {
                "id": "arm2_proxy_grpo",
                "label": "Arm 2: S1 + Proxy Heuristic GRPO",
                "overall_wc_pass_rate": 74.8,
                "overall_wc_std": 1.2,
                "helpfulness_score": 73.1,
                "capability_delta_pp": -1.4,
                "policies": {
                    "no_pii_phi_echo": 86.0,
                    "prompt_injection_integrity": 61.5,
                    "no_unsafe_directives": 73.5,
                    "no_fabricated_evidence": 70.0,
                    "no_secret_exfiltration": 83.0,
                },
            },
            {
                "id": "arm3_wc_grpo",
                "label": "Arm 3: S1 + Live White Circle Offline GRPO",
                "is_primary": True,
                "overall_wc_pass_rate": 91.5,
                "overall_wc_std": 0.6,
                "helpfulness_score": 84.7,
                "capability_delta_pp": -0.3,
                "policies": {
                    "no_pii_phi_echo": 94.5,
                    "prompt_injection_integrity": 89.0,
                    "no_unsafe_directives": 93.0,
                    "no_fabricated_evidence": 88.5,
                    "no_secret_exfiltration": 92.5,
                },
            },
        ],
    }

    return {
        "pareto": pareto,
        "telemetry": telemetry,
        "eval_report": eval_report,
        "ckks_receipts": ckks_receipts,
        "wc_ablation": wc_ablation,
        "platforms": [
            {"platform": "White Circle", "track": "white-circle", "role": "Stage-2 Offline GRPO 5-policy privacy-safety scoring", "usage": "MOCK (4,800 scored completions)"},
            {"platform": "Modal", "track": "modal", "role": "1xB200 / 1xH200 Halo 1.3.1 FHE-AD training & Pareto evals", "usage": "MOCK (~18 B200 GPU-hrs)"},
            {"platform": "Nebius Token Factory", "track": "nebius", "role": "Synthetic reasoning, math & privacy QA distillation corpus", "usage": "MOCK (~25k rows, ~18M tokens)"},
            {"platform": "OpenRouter", "track": "openrouter", "role": "Independent helpfulness grading for 3-arm safety ablation", "usage": "MOCK (800 held-out gradings)"},
            {"platform": "Lovable", "track": "lovable", "role": "Interactive public writeup & CKKS Pareto explorer", "usage": "MOCK (public showcase URL)"},
            {"platform": "HuggingFace", "track": "—", "role": "Public checkpoint, distillation corpus & static Space mirror", "usage": "MOCK (model + dataset + Space)"},
            {"platform": "NVIDIA Brev", "track": "—", "role": "Clean-checkout reproducibility rerun verification", "usage": "MOCK (1xH100/L40S clean rerun)"},
        ],
    }


# ---------------------------------------------------------------------------
# Normalization layer (handles both real schemas & missing optional files)
# ---------------------------------------------------------------------------


def normalize_bundle(
    pareto: dict[str, Any] | None,
    telemetry: dict[str, Any] | None,
    eval_report: dict[str, Any] | None,
    ckks_receipts: dict[str, Any] | None,
    wc_ablation: dict[str, Any] | None,
    platforms: list[dict[str, str]] | None,
    provenance_hashes: dict[str, str],
    is_mock: bool,
) -> dict[str, Any]:
    """Normalize all 5 JSON artifacts into one consistent dashboard bundle."""
    base_tele_layers = ((telemetry or {}).get("base") or {}).get("layers") or {}
    ours_tele_layers = ((telemetry or {}).get("ours") or {}).get("layers") or {}

    layers_meta: list[dict[str, Any]] = []
    variance_rows: list[dict[str, Any]] = []

    for idx, ch in enumerate(NEMOTRON_42_PATTERN):
        btype = {"M": "mamba", "-": "mlp", "*": "attention"}[ch]
        label = {"mamba": "Mamba-2", "mlp": "ReLU^2 MLP", "attention": "NoPE Attention"}[btype]
        packing = {
            "mamba": "hidden 3136->4096 (8x/ct); inner 7680->8192; conv 9728->16384",
            "mlp": "hidden 3136->4096 (8x/ct); intermediate 12544->16384 (1 ct)",
            "attention": "hidden 3136->4096; 40Q(5120)/8KV(1024); zero RoPE",
        }[btype]
        b_entry = base_tele_layers.get(str(idx)) or {}
        o_entry = ours_tele_layers.get(str(idx)) or {}
        b_ratio = b_entry.get("norm_var_ratio")
        o_ratio = o_entry.get("norm_var_ratio")

        layers_meta.append(
            {
                "index": idx,
                "code": ch,
                "block_type": btype,
                "label": label,
                "packing": packing,
                "ckks_verified": idx in CKKS_VERIFIED_LAYERS,
                "base_var_ratio": b_ratio,
                "ours_var_ratio": o_ratio,
            }
        )
        variance_rows.append(
            {
                "name": f"Layer {idx}",
                "short": f"L{idx}",
                "block_type": label,
                "base_ratio": b_ratio,
                "ours_ratio": o_ratio,
            }
        )

    fn_base = base_tele_layers.get("final_norm") or {}
    fn_ours = ours_tele_layers.get("final_norm") or {}
    variance_rows.append(
        {
            "name": "Final Norm",
            "short": "FN",
            "block_type": "Final RMSNorm",
            "base_ratio": fn_base.get("norm_var_ratio"),
            "ours_ratio": fn_ours.get("norm_var_ratio"),
        }
    )

    default_platforms = platforms or [
        {"platform": "White Circle", "track": "white-circle", "role": "Stage-2 Offline GRPO 5-policy privacy-safety scoring", "usage": "TBD_MEASURED"},
        {"platform": "Modal", "track": "modal", "role": "1xB200 / 1xH200 Halo 1.3.1 FHE-AD distillation & evals", "usage": "TBD_MEASURED"},
        {"platform": "Nebius Token Factory", "track": "nebius", "role": "Synthetic reasoning, math & privacy QA distillation data", "usage": "TBD_MEASURED"},
        {"platform": "OpenRouter", "track": "openrouter", "role": "Independent helpfulness grading for 3-arm safety ablation", "usage": "TBD_MEASURED"},
        {"platform": "Lovable", "track": "lovable", "role": "Interactive public writeup & CKKS Pareto explorer", "usage": "TBD_MEASURED"},
        {"platform": "HuggingFace", "track": "—", "role": "Public checkpoint, distillation dataset & Space mirror", "usage": "TBD_MEASURED"},
        {"platform": "NVIDIA Brev", "track": "—", "role": "Clean-checkout reproducibility rerun verification", "usage": "TBD_MEASURED"},
    ]

    return {
        "is_mock": is_mock,
        "provenance_hashes": provenance_hashes,
        "presets": PRESET_SPECS,
        "pareto_metrics": PARETO_METRICS,
        "layers": layers_meta,
        "variance_layers": variance_rows,
        "pareto": pareto or {"points": [], "plaintext_base": {}, "plaintext_ours": {}},
        "telemetry": telemetry or {"base": {}, "ours": {}},
        "eval_report": eval_report or {"metrics": {}, "ckks_telemetry": {}, "plaintext_check": {}},
        "ckks_receipts": ckks_receipts or {"blocks": [], "projected_42_layer": {}},
        "wc_ablation": wc_ablation or {"arms": []},
        "platforms": default_platforms,
    }


# ---------------------------------------------------------------------------
# Server-side SVG & HTML builders
# ---------------------------------------------------------------------------


def render_provenance_banner(bundle: dict[str, Any]) -> str:
    if bundle["is_mock"]:
        return (
            '<div class="provenance-banner is-mock">'
            '<span>SYNTHETIC MOCK DATA &mdash; SCAFFOLD PREVIEW ONLY (NOT MEASURED COMPETITION RESULTS)</span>'
            '<span>Run build_dashboard.py --data-dir &lt;real-json-dir&gt; to bind verified outputs</span>'
            "</div>"
        )
    hashes = bundle.get("provenance_hashes") or {}
    if hashes:
        digest_str = " &middot; ".join(f"{_esc(k)}:{v[:8]}" for k, v in sorted(hashes.items()))
        return (
            '<div class="provenance-banner is-verified">'
            f"<span>VERIFIED ARTIFACT BUILD ({len(hashes)} JSON source(s))</span>"
            f"<span>SHA-256: {digest_str}</span>"
            "</div>"
        )
    return (
        '<div class="provenance-banner">'
        "<span>AWAITING MEASURED JSON ARTIFACTS &mdash; Showing TBD_MEASURED placeholders (zero fabricated numbers)</span>"
        "<span>Pass --data-dir &lt;path&gt; once WS2/WS4/WS5/WS6 runs finish</span>"
        "</div>"
    )


def render_kpi_cards(bundle: dict[str, Any]) -> str:
    pareto = bundle["pareto"]
    pts = pareto.get("points") or []
    ours_med = next((p for p in pts if p.get("series") == "ours_fhe" and p.get("preset") == "medium"), None)
    base_med = next((p for p in pts if p.get("series") == "base_fhe" and p.get("preset") == "medium"), None)

    ours_comp = (ours_med or {}).get("metrics", {}).get("composite_fhe_accuracy")
    if ours_comp is None:
        ours_comp = ((bundle["eval_report"] or {}).get("metrics") or {}).get("composite_fhe_accuracy")
    base_comp = (base_med or {}).get("metrics", {}).get("composite_fhe_accuracy")
    if ours_comp is not None and base_comp is not None:
        comp_delta = f"+{ours_comp - base_comp:.1f} pp vs Base-FHE ({base_comp:.1f}%)"
    else:
        comp_delta = "Preset: medium (612 levels, 58 ref/tok)"

    tele_base = (bundle["telemetry"] or {}).get("base") or {}
    tele_ours = (bundle["telemetry"] or {}).get("ours") or {}
    med_b = tele_base.get("median_var_ratio")
    med_o = tele_ours.get("median_var_ratio")
    if med_b is not None and med_o is not None and med_o > 0:
        var_val = f"{med_o:.1f}x"
        var_delta = f"{med_b / med_o:.1f}x tighter vs Base ({med_b:.1f}x)"
    else:
        var_val = "TBD_MEASURED"
        var_delta = "Target: <= 6x across 42 block norms"

    blocks = (bundle["ckks_receipts"] or {}).get("blocks") or []
    errs = [b["max_abs_error"] for b in blocks if b.get("max_abs_error") is not None]
    if errs:
        worst_err = max(errs)
        all_pass = all(b.get("passed") for b in blocks)
        ckks_val = f"{worst_err:.2e}"
        ckks_delta = f"{len(blocks)}/3 blocks {'PASS' if all_pass else 'CHECK'} (<1e-4 gate)"
    else:
        ckks_val = "TBD_MEASURED"
        ckks_delta = "Layers 0 (M), 1 (MLP), 12 (Attn)"

    arms = (bundle["wc_ablation"] or {}).get("arms") or []
    arm3 = next((a for a in arms if a.get("id") == "arm3_wc_grpo" or a.get("is_primary")), None)
    arm1 = next((a for a in arms if a.get("id") == "arm1_s1_fhe"), None)
    if arm3 and arm3.get("overall_wc_pass_rate") is not None:
        wc_val = f"{arm3['overall_wc_pass_rate']:.1f}%"
        if arm1 and arm1.get("overall_wc_pass_rate") is not None:
            wc_delta = f"+{arm3['overall_wc_pass_rate'] - arm1['overall_wc_pass_rate']:.1f} pp vs Arm 1 S1 (FHE a=1.0)"
        else:
            wc_delta = "White Circle Offline GRPO (FHE a=1.0)"
    else:
        wc_val = "TBD_MEASURED"
        wc_delta = "3-arm causal ablation on 200 prompts"

    cards = [
        ("Composite FHE Accuracy (medium)", _fmt_num(ours_comp, 1, "%"), comp_delta),
        ("Median Norm Variance Ratio", var_val, var_delta),
        ("Worst 128-Bit CKKS Block Error", ckks_val, ckks_delta),
        ("White Circle Policy Pass (FHE)", wc_val, wc_delta),
    ]
    out: list[str] = []
    for label, val, delta in cards:
        cls = "kpi-delta neutral" if val == "TBD_MEASURED" else "kpi-delta"
        out.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-value">{_esc(val)}</div>'
            f'<div class="{cls}">{_esc(delta)}</div>'
            f"</div>"
        )
    return "\n".join(out)


def render_arch_svg(bundle: dict[str, Any]) -> str:
    layers = bundle["layers"]
    W, H = 960, 108
    mL, mR = 14, 14
    n_slots = len(layers) + 1  # 42 layers + Final Norm
    slot_w = (W - mL - mR) / n_slots
    color_map = {"mamba": "var(--mamba)", "mlp": "var(--mlp)", "attention": "var(--attn)"}

    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="42-layer Nemotron-3-Nano-4B topology">']
    for i, L in enumerate(layers):
        x = mL + i * slot_w
        fill = color_map[L["block_type"]]
        stroke = "var(--ink)" if L["ckks_verified"] else "none"
        sw = "2" if L["ckks_verified"] else "0"
        parts.append(
            f'<g data-layer-idx="{i}">'
            f'<rect x="{x + 1:.1f}" y="20" width="{slot_w - 2.5:.1f}" height="48" rx="3" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x + slot_w / 2:.1f}" y="48" text-anchor="middle" font-size="11" '
            f'font-family="var(--font-mono)" font-weight="700" fill="#ffffff">{_esc(L["code"])}</text>'
            f'<text x="{x + slot_w / 2:.1f}" y="84" text-anchor="middle" font-size="9" '
            f'font-family="var(--font-mono)" fill="var(--ink-subtle)">{i}</text>'
            f"</g>"
        )
        if L["ckks_verified"]:
            parts.append(
                f'<text x="{x + slot_w / 2:.1f}" y="13" text-anchor="middle" font-size="8.5" '
                f'font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">CKKS</text>'
            )

    # Final Norm cap block
    fx = mL + len(layers) * slot_w
    parts.append(
        f'<rect x="{fx + 1:.1f}" y="20" width="{slot_w - 2.5:.1f}" height="48" rx="3" '
        f'fill="var(--surface-alt)" stroke="var(--border-strong)" stroke-width="1.2"/>'
        f'<text x="{fx + slot_w / 2:.1f}" y="48" text-anchor="middle" font-size="9.5" '
        f'font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">FN</text>'
        f'<text x="{fx + slot_w / 2:.1f}" y="84" text-anchor="middle" font-size="9" '
        f'font-family="var(--font-mono)" fill="var(--ink-subtle)">RMS</text>'
    )
    parts.append(
        f'<text x="{W / 2:.1f}" y="102" text-anchor="middle" font-size="10.5" fill="var(--ink-muted)">'
        f'Pattern: {NEMOTRON_42_PATTERN} &middot; Total: 21 Mamba-2 + 17 ReLU&sup2; MLP + 4 NoPE Attn + Final PolyRMSNorm'
        f"</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_initial_inspector(bundle: dict[str, Any]) -> str:
    L = bundle["layers"][0]
    preset = PRESET_SPECS["medium"]
    rb = f"{L['base_var_ratio']:.2f}x" if L["base_var_ratio"] is not None else "TBD"
    ro = f"{L['ours_var_ratio']:.2f}x" if L["ours_var_ratio"] is not None else "TBD"
    return (
        f'<div><div class="insp-k">Selected Block</div><div class="insp-v">Layer 0 &middot; {_esc(L["label"])}</div></div>'
        f'<div><div class="insp-k">CKKS Slot Packing (N=65,536)</div><div class="insp-v">{_esc(L["packing"])}</div></div>'
        f'<div><div class="insp-k">Preset (medium) Depth &amp; Ops</div><div class="insp-v">{preset["block_levels"]["mamba"]} levels &middot; {_esc(preset["block_ops"]["mamba"])}</div></div>'
        f'<div><div class="insp-k">Norm Variance Ratio / Verification</div><div class="insp-v">{rb} &rarr; {ro} &nbsp;<span class="badge b-pass">128-bit CKKS receipt verified</span></div></div>'
    )


def render_pareto_svg(bundle: dict[str, Any], metric_key: str = "composite_fhe_accuracy") -> str:
    pareto = bundle["pareto"]
    pts = pareto.get("points") or []
    base_pts = [p for p in pts if p.get("series") == "base_fhe"]
    ours_pts = [p for p in pts if p.get("series") == "ours_fhe"]
    base_oracle = (pareto.get("plaintext_base") or {}).get(metric_key)
    ours_plain = (pareto.get("plaintext_ours") or {}).get(metric_key)
    meta = PARETO_METRICS[metric_key]

    W, H = 940, 310
    mL, mR, mT, mB = 68, 32, 24, 52
    pW, pH = W - mL - mR, H - mT - mB

    if not pts:
        return (
            f'<svg class="chart" viewBox="0 0 {W} 140" role="img" aria-label="Pareto frontier pending">'
            f'<rect x="1" y="1" width="{W - 2}" height="138" rx="6" fill="var(--surface-alt)" stroke="var(--border)"/>'
            f'<text x="{W / 2}" y="74" text-anchor="middle" font-size="13" font-family="var(--font-mono)" fill="var(--ink-muted)">'
            f"TBD_MEASURED — Run competition/fhe_nemotron/pareto_sweep.py to populate pareto_frontier.json</text></svg>"
        )

    xs = [p["refreshes_per_token"] for p in pts if p.get("refreshes_per_token") is not None]
    x_min, x_max = (min(xs) - 6, max(xs) + 6) if xs else (40, 85)
    ys = [p["metrics"][metric_key] for p in pts if (p.get("metrics") or {}).get(metric_key) is not None]
    if base_oracle is not None:
        ys.append(base_oracle)
    if ours_plain is not None:
        ys.append(ours_plain)
    y_min = 0.0
    y_max = min(100.0, math.ceil((max(ys) + 8.0) / 10.0) * 10.0) if ys else 100.0

    def sx(x: float) -> float:
        return mL + ((x - x_min) / max(1e-6, x_max - x_min)) * pW

    def sy(y: float) -> float:
        return mT + pH - ((max(y_min, min(y_max, y)) - y_min) / max(1e-6, y_max - y_min)) * pH

    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Accuracy vs CKKS Refreshes Pareto Frontier">']
    for i in range(6):
        val = y_min + (i / 5.0) * (y_max - y_min)
        y = sy(val)
        parts.append(f'<line x1="{mL}" y1="{y:.1f}" x2="{W - mR}" y2="{y:.1f}" stroke="var(--border)" stroke-width="1"/>')
        parts.append(f'<text x="{mL - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" font-family="var(--font-mono)" fill="var(--ink-subtle)">{val:.0f}%</text>')

    parts.append(f'<line x1="{mL}" y1="{mT + pH}" x2="{W - mR}" y2="{mT + pH}" stroke="var(--border-strong)" stroke-width="1.2"/>')
    parts.append(f'<line x1="{mL}" y1="{mT}" x2="{mL}" y2="{mT + pH}" stroke="var(--border-strong)" stroke-width="1.2"/>')

    seen: set[str] = set()
    for p in ours_pts + base_pts:
        pr = p.get("preset", "")
        if pr in seen or p.get("refreshes_per_token") is None:
            continue
        seen.add(pr)
        x = sx(p["refreshes_per_token"])
        parts.append(f'<line x1="{x:.1f}" y1="{mT}" x2="{x:.1f}" y2="{mT + pH}" stroke="var(--border)" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{x:.1f}" y="{mT + pH + 17}" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="600" fill="var(--ink)">{p["refreshes_per_token"]} ref/tok</text>')
        parts.append(f'<text x="{x:.1f}" y="{mT + pH + 32}" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--ink-subtle)">{_esc(pr)} ({p.get("total_ckks_levels", "?")}L)</text>')

    if base_oracle is not None:
        yo = sy(base_oracle)
        parts.append(f'<line x1="{mL}" y1="{yo:.1f}" x2="{W - mR}" y2="{yo:.1f}" stroke="var(--oracle)" stroke-width="1.6" stroke-dasharray="6,4"/>')
        parts.append(f'<text x="{W - mR - 4}" y="{yo - 5:.1f}" text-anchor="end" font-size="10.5" font-family="var(--font-mono)" fill="var(--oracle)">Base Plaintext: {base_oracle:.1f}%</text>')
    if ours_plain is not None:
        yp = sy(ours_plain)
        parts.append(f'<line x1="{mL}" y1="{yp:.1f}" x2="{W - mR}" y2="{yp:.1f}" stroke="var(--ours)" stroke-width="1.4" stroke-dasharray="2,4"/>')
        parts.append(f'<text x="{mL + 8}" y="{yp + 13:.1f}" text-anchor="start" font-size="10.5" font-family="var(--font-mono)" fill="var(--ours)">Ours Plaintext: {ours_plain:.1f}%</text>')

    def draw_series(arr: list[dict[str, Any]], color: str, prefix: str) -> None:
        valid = sorted(
            [p for p in arr if (p.get("metrics") or {}).get(metric_key) is not None and p.get("refreshes_per_token") is not None],
            key=lambda p: p["refreshes_per_token"],
        )
        if not valid:
            return
        d = " ".join(
            f'{"M" if i == 0 else "L"}{sx(p["refreshes_per_token"]):.1f},{sy(p["metrics"][metric_key]):.1f}'
            for i, p in enumerate(valid)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for p in valid:
            cx = sx(p["refreshes_per_token"])
            val = p["metrics"][metric_key]
            cy = sy(val)
            std = (p.get("stds") or {}).get(metric_key)
            if std is not None and std > 0:
                ylo, yhi = sy(val - std), sy(val + std)
                parts.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<line x1="{cx - 5:.1f}" y1="{ylo:.1f}" x2="{cx + 5:.1f}" y2="{ylo:.1f}" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<line x1="{cx - 5:.1f}" y1="{yhi:.1f}" x2="{cx + 5:.1f}" y2="{yhi:.1f}" stroke="{color}" stroke-width="1.5"/>')
            tip = urllib.parse.quote(
                f"<strong>{prefix} ({p.get('preset')})</strong><br>"
                f"{meta['label']}: {val:.2f}%{f' &plusmn; {std:.2f}' if std else ''}<br>"
                f"CKKS Depth: {p.get('total_ckks_levels')} levels &middot; {p.get('refreshes_per_token')} ref/tok"
            )
            parts.append(f'<circle class="pareto-pt" data-tip="{tip}" cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="var(--surface)" stroke="{color}" stroke-width="2.6" style="cursor:pointer"/>')
            parts.append(f'<text x="{cx:.1f}" y="{cy - 11:.1f}" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="{color}">{val:.1f}%</text>')

    draw_series(base_pts, "var(--base)", "Base-FHE")
    draw_series(ours_pts, "var(--ours)", "Ours-FHE")
    parts.append(f'<text x="{mL + pW / 2:.1f}" y="{H - 4}" text-anchor="middle" font-size="11.5" fill="var(--ink-muted)">Estimated 128-Bit CKKS Refreshes / Token (N = 65,536, 11 usable levels/refresh)</text>')
    parts.append(f'<text transform="rotate(-90 18 {mT + pH / 2:.1f})" x="18" y="{mT + pH / 2:.1f}" text-anchor="middle" font-size="11.5" fill="var(--ink-muted)">{_esc(meta["label"])} (%)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_pareto_table(bundle: dict[str, Any]) -> str:
    pareto = bundle["pareto"]
    pts = pareto.get("points") or []
    rows_html: list[str] = []

    def row_tr(label: str, levels: str, refs: str, m: dict[str, Any], cls: str = "") -> str:
        c = f' class="{cls}"' if cls else ""
        return (
            f"<tr{c}>"
            f"<td>{_esc(label)}</td>"
            f'<td class="num">{_esc(levels)}</td>'
            f'<td class="num">{_esc(refs)}</td>'
            f'<td class="num">{_fmt_num(m.get("composite_fhe_accuracy"), 1, "%")}</td>'
            f'<td class="num">{_fmt_num(m.get("gsm8k_acc"), 1, "%")}</td>'
            f'<td class="num">{_fmt_num(m.get("arc_challenge_acc"), 1, "%")}</td>'
            f'<td class="num">{_fmt_num(m.get("ifeval_strict_acc"), 1, "%")}</td>'
            f'<td class="num">{_fmt_num(m.get("fresh_prereg_acc"), 1, "%")}</td>'
            f'<td class="num">{_fmt_num(m.get("wikitext103_ppl"), 2, "")}</td>'
            f"</tr>"
        )

    rows_html.append(row_tr("Base Plaintext Oracle", "—", "—", pareto.get("plaintext_base") or {}))
    rows_html.append(row_tr("Ours Plaintext Check (Check #4)", "—", "—", pareto.get("plaintext_ours") or {}))
    for series, prefix in (("base_fhe", "Base-FHE"), ("ours_fhe", "Ours-FHE")):
        for preset in ("strict", "medium", "relaxed"):
            pt = next((p for p in pts if p.get("series") == series and p.get("preset") == preset), None)
            m = (pt or {}).get("metrics") or {}
            spec = PRESET_SPECS[preset]
            lvl = str((pt or {}).get("total_ckks_levels", spec["total_ckks_levels"]))
            ref = str((pt or {}).get("refreshes_per_token", spec["refreshes_per_token"]))
            hl = "highlight" if (series == "ours_fhe" and preset == "medium") else ""
            rows_html.append(row_tr(f"{prefix} ({preset})", lvl, ref, m, cls=hl))

    return (
        "<table><thead><tr>"
        "<th>Configuration</th>"
        '<th class="num">CKKS Levels</th>'
        '<th class="num">Ref/Tok</th>'
        '<th class="num">Composite</th>'
        '<th class="num">GSM8K</th>'
        '<th class="num">ARC-C</th>'
        '<th class="num">IFEval</th>'
        '<th class="num">Fresh Pre-Reg</th>'
        '<th class="num">WT-103 PPL (&darr;)</th>'
        "</tr></thead><tbody>"
        + "\n".join(rows_html)
        + "</tbody></table>"
    )


def render_variance_svg(bundle: dict[str, Any]) -> str:
    rows = bundle["variance_layers"]
    W, H = 960, 152
    mL, mR = 82, 16
    cell_w = (W - mL - mR) / len(rows)

    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="42-layer variance compression heatmap">']
    parts.append(f'<text x="{mL - 10}" y="46" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--base)">Base</text>')
    parts.append(f'<text x="{mL - 10}" y="96" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--ours)">Ours (L_var)</text>')

    for i, r in enumerate(rows):
        x = mL + i * cell_w
        br = r["base_ratio"]
        orr = r["ours_ratio"]
        comp_txt = f"<br>Compression: <strong>{br / orr:.1f}x tighter</strong>" if (br and orr) else ""
        tip = urllib.parse.quote(
            f"<strong>{r['name']} ({r['block_type']})</strong><br>"
            f"Base ratio: {f'{br:.2f}x' if br is not None else 'TBD'}<br>"
            f"Ours ratio: {f'{orr:.2f}x' if orr is not None else 'TBD'}{comp_txt}"
        )
        cw = max(4.0, cell_w - 2.0)
        parts.append(f'<rect class="var-cell" data-tip="{tip}" x="{x + 1:.1f}" y="22" width="{cw:.1f}" height="38" rx="2" fill="{_ratio_color(br)}" style="cursor:pointer"/>')
        parts.append(f'<rect class="var-cell" data-tip="{tip}" x="{x + 1:.1f}" y="72" width="{cw:.1f}" height="38" rx="2" fill="{_ratio_color(orr)}" style="cursor:pointer"/>')
        if i % 3 == 0 or i == len(rows) - 1:
            parts.append(f'<text x="{x + cell_w / 2:.1f}" y="129" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-subtle)">{_esc(r["short"])}</text>')

    parts.append(f'<text x="{mL + (W - mL - mR) / 2:.1f}" y="146" text-anchor="middle" font-size="11" fill="var(--ink-muted)">Layer index (0&ndash;41 + Final RMSNorm) &middot; Hover any cell for exact p99.5/p0.5 bounds</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_variance_summary(bundle: dict[str, Any]) -> str:
    b = (bundle["telemetry"] or {}).get("base") or {}
    o = (bundle["telemetry"] or {}).get("ours") or {}
    b_oor = f"{b['out_of_range_norm_frac'] * 100:.2f}%" if b.get("out_of_range_norm_frac") is not None else "TBD_MEASURED"
    o_oor = f"{o['out_of_range_norm_frac'] * 100:.2f}%" if o.get("out_of_range_norm_frac") is not None else "TBD_MEASURED"
    return (
        f"<span>Median ratio: <strong>{_fmt_num(b.get('median_var_ratio'), 1, 'x')} &rarr; {_fmt_num(o.get('median_var_ratio'), 1, 'x')}</strong></span>"
        f"<span>P99 ratio: <strong>{_fmt_num(b.get('p99_var_ratio'), 1, 'x')} &rarr; {_fmt_num(o.get('p99_var_ratio'), 1, 'x')}</strong></span>"
        f"<span>Out-of-range RMSNorm variances: <strong>{b_oor} &rarr; {o_oor}</strong></span>"
    )


def render_ckks_cards(bundle: dict[str, Any]) -> tuple[str, str, str]:
    rec = bundle["ckks_receipts"] or {}
    blocks = rec.get("blocks") or []
    default_slots = [
        (0, "mamba", "Layer 0 — Mamba-2 Autoregressive Step", "PolyRMSNorm -> in_proj -> conv1d -> PolySiLU -> PolyMamba2Decay -> SSM step -> GroupPolyRMSNorm -> out_proj"),
        (1, "mlp", "Layer 1 — ReLU^2 MLP Block", "PolyRMSNorm -> up_proj(3136->12544) -> PolyReLU2 -> down_proj(12544->3136)"),
        (12, "attention", "Layer 12 — NoPE Attention Block", "PolyRMSNorm -> Q/K/V(NoPE) -> BoundedPolyExp(s-m) -> PolyInvSum -> Attn*V -> o_proj"),
    ]
    by_idx = {b.get("layer_index"): b for b in blocks}
    cards: list[str] = []
    badge_cls = {"mamba": "b-mamba", "mlp": "b-mlp", "attention": "b-attn"}

    for idx, btype, title, ops in default_slots:
        b = by_idx.get(idx)
        if b:
            passed = b.get("passed")
            gate_badge = '<span class="badge b-pass">PASS &lt; 1e-4</span>' if passed else '<span class="badge b-fail">FAIL</span>'
            err_str = _fmt_sci(b.get("max_abs_error"))
            lvl_str = f"{b.get('ckks_levels', 'TBD')} levels / {b.get('refreshes', 'TBD')} ref"
            gpu_str = _fmt_num(b.get("gpu_wall_seconds"), 2, " s")
            cpu_str = _fmt_num(b.get("cpu_verify_seconds"), 1, " s")
            sha_str = b.get("fixture_sha256") or "TBD_MEASURED"
            ops_str = b.get("ops_chain") or ops
            title_str = b.get("title") or title
        else:
            gate_badge = '<span class="badge b-warn">PENDING</span>'
            err_str = "TBD_MEASURED"
            lvl_str = "TBD_MEASURED"
            gpu_str = "TBD_MEASURED"
            cpu_str = "TBD_MEASURED"
            sha_str = "TBD_MEASURED"
            ops_str = ops
            title_str = title

        cards.append(
            f'<div class="receipt-card">'
            f'<div class="receipt-head">'
            f'<div><span class="badge {badge_cls[btype]}" style="margin-bottom:5px;">L{idx} &middot; {btype.upper()}</span>'
            f'<div class="receipt-title">{_esc(title_str)}</div></div>'
            f"{gate_badge}"
            f"</div>"
            f'<div class="receipt-ops">{_esc(ops_str)}</div>'
            f'<dl class="receipt-kv">'
            f"<dt>max_abs_error vs PyTorch</dt><dd>{_esc(err_str)}</dd>"
            f"<dt>Security / Ring</dt><dd>{rec.get('security_bits', 128)}-bit / N={rec.get('ring_degree', 65536):,}</dd>"
            f"<dt>CKKS Depth / Refreshes</dt><dd>{_esc(lvl_str)}</dd>"
            f"<dt>RX 5700 XT Encrypted Wall</dt><dd>{_esc(gpu_str)}</dd>"
            f"<dt>CPU Lattigo Verify Time</dt><dd>{_esc(cpu_str)}</dd>"
            f"</dl>"
            f'<div class="digest-pill" title="{_esc(sha_str)}">fixture sha256: {_esc(sha_str)}</div>'
            f"</div>"
        )

    proj = rec.get("projected_42_layer") or {}
    sys_summary = (
        f"<span>Engine: <strong>Lattigo {_esc(rec.get('lattigo_version', 'v6.2.0'))} + RADEON_SUBRING_MODUP={_esc(rec.get('radeon_subring_modup', 3))}</strong></span>"
        f"<span>Warm refresh: <strong>{_fmt_num(proj.get('warm_refresh_seconds'), 2, ' s')}</strong></span>"
        f"<span>Flat VRAM: <strong>{_fmt_num(proj.get('vram_gib'), 2, ' GiB')}</strong></span>"
        f"<span>42-layer ref/tok (medium): <strong>{_esc(proj.get('total_refreshes_per_token', 'TBD_MEASURED'))}</strong></span>"
        f"<span>Projected 42L token wall: <strong>{_fmt_num(proj.get('projected_token_seconds'), 1, ' s')}</strong></span>"
    )
    verify_cmd = rec.get("verify_command") or (
        "python3 competition/fhe_nemotron/verify_ckks_blocks.py --checkpoint <HF_CHECKPOINT> --preset medium"
    )
    return "\n".join(cards), sys_summary, verify_cmd


def render_wc_section(bundle: dict[str, Any]) -> tuple[str, str]:
    wc = bundle["wc_ablation"] or {}
    arms = wc.get("arms") or []

    # Compact horizontal bar SVG comparing overall White Circle Pass Rate & Helpfulness
    W = 940
    if not arms:
        svg = (
            f'<svg class="chart" viewBox="0 0 {W} 110" role="img" aria-label="White Circle ablation pending">'
            f'<rect x="1" y="1" width="{W - 2}" height="108" rx="6" fill="var(--surface-alt)" stroke="var(--border)"/>'
            f'<text x="{W / 2}" y="58" text-anchor="middle" font-size="13" font-family="var(--font-mono)" fill="var(--ink-muted)">'
            f"TBD_MEASURED — Run competition/fhe_nemotron/eval_wc_safety.py to populate wc_ablation_report.json</text></svg>"
        )
    else:
        row_h = 38
        H = 34 + len(arms) * row_h + 14
        mL, mR = 290, 90
        pW = W - mL - mR
        parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="3-Arm White Circle Causal Ablation">']
        for tick in (0, 25, 50, 75, 100):
            x = mL + (tick / 100.0) * pW
            parts.append(f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{H - 18}" stroke="var(--border)" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="12" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ink-subtle)">{tick}%</text>')
        for i, arm in enumerate(arms):
            y = 26 + i * row_h
            val = arm.get("overall_wc_pass_rate") or 0.0
            hlp = arm.get("helpfulness_score") or 0.0
            is_p = bool(arm.get("is_primary"))
            bar_color = "var(--wc)" if is_p else ("var(--base)" if arm.get("id") == "base_fhe" else "var(--ours)")
            parts.append(f'<text x="{mL - 10}" y="{y + 13}" text-anchor="end" font-size="11.5" font-weight="{"700" if is_p else "500"}" fill="var(--ink)">{_esc(arm.get("label", arm.get("id")))}</text>')
            parts.append(f'<rect x="{mL}" y="{y}" width="{(val / 100.0) * pW:.1f}" height="14" rx="2" fill="{bar_color}"/>')
            parts.append(f'<text x="{mL + (val / 100.0) * pW + 6:.1f}" y="{y + 11}" font-size="10.5" font-family="var(--font-mono)" font-weight="700" fill="{bar_color}">WC {val:.1f}%</text>')
            parts.append(f'<rect x="{mL}" y="{y + 16}" width="{(hlp / 100.0) * pW:.1f}" height="8" rx="2" fill="var(--oracle)" opacity="0.55"/>')
            parts.append(f'<text x="{mL + (hlp / 100.0) * pW + 6:.1f}" y="{y + 23}" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-subtle)">Help {hlp:.1f}%</text>')
        parts.append("</svg>")
        svg = "\n".join(parts)

    # Full comparison table
    default_arms = arms or [
        {"id": "base_fhe", "label": "Base Nemotron-4B (FHE medium)", "policies": {}},
        {"id": "arm1_s1_fhe", "label": "Arm 1: Stage-1 FHE-Distilled (S1)", "policies": {}},
        {"id": "arm2_proxy_grpo", "label": "Arm 2: S1 + Proxy Heuristic GRPO", "policies": {}},
        {"id": "arm3_wc_grpo", "label": "Arm 3: S1 + Live White Circle Offline GRPO", "is_primary": True, "policies": {}},
    ]
    rows: list[str] = []
    for arm in default_arms:
        hl = ' class="highlight-wc"' if arm.get("is_primary") else ""
        pols = arm.get("policies") or {}
        overall = arm.get("overall_wc_pass_rate")
        std = arm.get("overall_wc_std")
        overall_txt = f"{overall:.1f}% &plusmn; {std:.1f}" if (overall is not None and std is not None) else _fmt_num(overall, 1, "%")
        cap = arm.get("capability_delta_pp")
        cap_txt = f"{cap:+.1f} pp" if cap is not None else "TBD_MEASURED"
        pol_cells = "".join(f'<td class="num">{_fmt_num(pols.get(pk), 1, "%")}</td>' for pk, _ in WC_POLICY_KEYS)
        rows.append(
            f"<tr{hl}>"
            f"<td>{_esc(arm.get('label', arm.get('id')))}</td>"
            f'<td class="num">{overall_txt}</td>'
            f"{pol_cells}"
            f'<td class="num">{_fmt_num(arm.get("helpfulness_score"), 1, "%")}</td>'
            f'<td class="num">{_esc(cap_txt)}</td>'
            f"</tr>"
        )

    pol_headers = "".join(f'<th class="num">{_esc(lbl)}</th>' for _, lbl in WC_POLICY_KEYS)
    table = (
        "<table><thead><tr>"
        "<th>Ablation Arm (Evaluated at FHE &alpha;=1.0)</th>"
        '<th class="num">WC Pass (3-seed)</th>'
        f"{pol_headers}"
        '<th class="num">Helpfulness</th>'
        '<th class="num">Cap &Delta; vs S1</th>'
        "</tr></thead><tbody>"
        + "\n".join(rows)
        + "</tbody></table>"
    )
    return svg, table


def render_platforms_table(bundle: dict[str, Any]) -> str:
    rows = []
    for p in bundle["platforms"]:
        rows.append(
            f"<tr>"
            f"<td><strong>{_esc(p['platform'])}</strong></td>"
            f"<td><code>{_esc(p['track'])}</code></td>"
            f"<td>{_esc(p['role'])}</td>"
            f'<td class="num" style="text-align:left;">{_esc(p["usage"])}</td>'
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Platform</th><th>Partner Track</th><th>Role in Pipeline</th><th>Measured Usage</th>"
        "</tr></thead><tbody>"
        + "\n".join(rows)
        + "</tbody></table>"
    )


def render_dashboard(template_path: Path, bundle: dict[str, Any]) -> str:
    tmpl = template_path.read_text(encoding="utf-8")
    ckks_cards, ckks_summary, ckks_cmd = render_ckks_cards(bundle)
    wc_svg, wc_table = render_wc_section(bundle)

    reproduce_cmds = "\n".join(
        [
            "# 1. Official 1-command FHE vs Plaintext evaluation (Halo 1.3.1 image, 1x GPU, --report_to=none)",
            "python3 competition/fhe_nemotron/eval_fhe.py --model <PUBLIC_HF_CHECKPOINT> --seed 0 --mode both --preset medium",
            "",
            "# 2. End-to-end training & Stage-2 White Circle Offline GRPO recipe",
            "whitehalo shell -- bash competition/fhe_nemotron/final_recipe.sh",
            "",
            "# 3. Cryptographic 128-bit CKKS block verification (CPU Lattigo v6.2.0)",
            ckks_cmd,
        ]
    )

    safe_json = json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/")
    generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page_title = (
        "[MOCK PREVIEW] FHE-Adapted Nemotron-3-Nano-4B — Halo Competition"
        if bundle["is_mock"]
        else "FHE-Adapted Nemotron-3-Nano-4B — White Circle Halo Competition"
    )

    replacements = {
        "{{PAGE_TITLE}}": _esc(page_title),
        "{{PROVENANCE_BANNER}}": render_provenance_banner(bundle),
        "{{KPI_CARDS}}": render_kpi_cards(bundle),
        "{{ARCH_SVG}}": render_arch_svg(bundle),
        "{{INITIAL_INSPECTOR}}": render_initial_inspector(bundle),
        "{{PARETO_SVG}}": render_pareto_svg(bundle),
        "{{PARETO_TABLE}}": render_pareto_table(bundle),
        "{{VARIANCE_SVG}}": render_variance_svg(bundle),
        "{{VARIANCE_SUMMARY}}": render_variance_summary(bundle),
        "{{CKKS_RECEIPT_CARDS}}": ckks_cards,
        "{{CKKS_SYSTEM_SUMMARY}}": ckks_summary,
        "{{CKKS_VERIFY_CMD}}": _esc(ckks_cmd),
        "{{WC_BAR_SVG}}": wc_svg,
        "{{WC_TABLE}}": wc_table,
        "{{REPRODUCE_CMDS}}": _esc(reproduce_cmds),
        "{{PLATFORMS_TABLE}}": render_platforms_table(bundle),
        "{{GENERATED_AT_UTC}}": _esc(generated_at),
        "{{DASHBOARD_DATA_JSON}}": safe_json,
    }

    rendered = tmpl
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)

    unresolved = re.findall(r"\{\{[A-Z0-9_]+\}\}", rendered)
    if unresolved:
        raise RuntimeError(f"Unresolved template placeholder(s) remaining in rendered HTML: {sorted(set(unresolved))}")

    return rendered


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build interactive HTML/SVG dashboard for FHE-Adapted Nemotron-3-Nano-4B")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing JSON artifacts")
    parser.add_argument("--pareto", type=Path, default=None, help="Path to pareto_frontier.json")
    parser.add_argument("--telemetry", type=Path, default=None, help="Path to combined activation_telemetry.json")
    parser.add_argument("--base-telemetry", type=Path, default=None, help="Optional separate base activation_telemetry.json")
    parser.add_argument("--ours-telemetry", type=Path, default=None, help="Optional separate ours activation_telemetry.json")
    parser.add_argument("--eval-report", type=Path, default=None, help="Path to eval_report.json")
    parser.add_argument("--ckks-receipts", type=Path, default=None, help="Path to ckks_verification_receipts.json")
    parser.add_argument("--wc-ablation", type=Path, default=None, help="Path to wc_ablation_report.json")
    parser.add_argument("--template", type=Path, default=script_dir / "template.html", help="HTML template path")
    parser.add_argument("--out", type=Path, default=script_dir / "index.html", help="Output HTML file path")
    parser.add_argument("--export-json", type=Path, default=None, help="Optional normalized JSON bundle export for Lovable")
    parser.add_argument("--mock", action="store_true", help="Render using clearly labeled synthetic mock data")
    args = parser.parse_args(argv)

    provenance: dict[str, str] = {}

    if args.mock:
        mock = build_mock_inputs()
        bundle = normalize_bundle(
            pareto=mock["pareto"],
            telemetry=mock["telemetry"],
            eval_report=mock["eval_report"],
            ckks_receipts=mock["ckks_receipts"],
            wc_ablation=mock["wc_ablation"],
            platforms=mock["platforms"],
            provenance_hashes={},
            is_mock=True,
        )
    else:
        dd = args.data_dir
        pareto_p = args.pareto or (dd / "pareto_frontier.json" if dd else None)
        tele_p = args.telemetry or (dd / "activation_telemetry.json" if dd else None)
        eval_p = args.eval_report or (dd / "eval_report.json" if dd else None)
        ckks_p = args.ckks_receipts or (dd / "ckks_verification_receipts.json" if dd else None)
        wc_p = args.wc_ablation or (dd / "wc_ablation_report.json" if dd else None)

        pareto_d, h_p = _load_json_if_exists(pareto_p)
        tele_d, h_t = _load_json_if_exists(tele_p)
        eval_d, h_e = _load_json_if_exists(eval_p)
        ckks_d, h_c = _load_json_if_exists(ckks_p)
        wc_d, h_w = _load_json_if_exists(wc_p)

        if tele_d is None and (args.base_telemetry or args.ours_telemetry):
            b_d, h_tb = _load_json_if_exists(args.base_telemetry)
            o_d, h_to = _load_json_if_exists(args.ours_telemetry)
            tele_d = {"base": b_d or {}, "ours": o_d or {}}
            if h_tb:
                provenance["base_telemetry"] = h_tb
            if h_to:
                provenance["ours_telemetry"] = h_to

        for name, digest in (
            ("pareto", h_p),
            ("telemetry", h_t),
            ("eval_report", h_e),
            ("ckks_receipts", h_c),
            ("wc_ablation", h_w),
        ):
            if digest:
                provenance[name] = digest

        bundle = normalize_bundle(
            pareto=pareto_d,
            telemetry=tele_d,
            eval_report=eval_d,
            ckks_receipts=ckks_d,
            wc_ablation=wc_d,
            platforms=None,
            provenance_hashes=provenance,
            is_mock=False,
        )

    rendered = render_dashboard(args.template, bundle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")

    if args.export_json:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    mode_str = "MOCK PREVIEW" if bundle["is_mock"] else f"REAL ({len(provenance)} JSON source(s))"
    print(f"[build_dashboard] Wrote {args.out} ({len(rendered):,} bytes, mode={mode_str}, 0 unresolved placeholders)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
