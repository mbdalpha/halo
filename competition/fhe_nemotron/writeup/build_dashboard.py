#!/usr/bin/env python3
"""Build the writeup paper (writeup/index.html) from the measured receipts in results/.

Every number on the page is read from a receipt at build time; a missing receipt or field fails the build. Receipts
may be gzipped (``*.json.gz``) or JSON Lines (``*.jsonl``). Prose numbers written into template.html must sit inside an
element whose ``data-src`` names the results files that contain them, and the build fails on any that do not
(``check_cited_numbers``). The page is one self-contained HTML file: server-rendered SVG charts, inline CSS and JS,
no network requests.

The paper is one ``<article class="journal-paper">`` element that carries its own scoped ``<style>`` and ``<script>``.
``--fragment PATH`` also writes that element alone, ready to paste into a blog post.

    python3 competition/fhe_nemotron/writeup/build_dashboard.py [--out PATH] [--fragment PATH] [--export-json PATH]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import logging
import math
import re
import sys
from collections import Counter
from collections.abc import Callable
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PACKAGE_DIR.parents[1]

RECEIPTS = {
    # Accuracy: the post-trained model's 3-subsample eval, with the v1 prototype (028bf61e) and base arms.
    "eval": "results/halo_native/eval_3seed_halo_native.json",
    # Post-trained CKKS: compact summary, the 8x H100 single-token receipt and the 92-step decode (+ its stand-in).
    "ckks": "results/ckks/halo_native_ckks_summary.json",
    "run42": "results/ckks/receipt_cheddar_halo_8xh100_42l_d8.json.gz",
    "demo": "results/ckks/receipt_cheddar_halo_demo2_8xh100_d8.json.gz",
    "demo_standin": "results/ckks/receipt_plaintext_halo_demo2.json.gz",
    # Per-layer references on the v1 prototype's full-polynomial fixtures: the same 8x chain, and the exact-arithmetic stand-in.
    "run42_ref": "results/ckks/receipt_cheddar_overnight_8xh100_42l_d8.json",
    "exact42_ref": "results/ckks/receipt_final-p3-42layer-plaintext.json",
    # Latency progression.
    "day1": "results/ckks/gpu_summary_final.json",
    "speed": "results/ckks/overnight_summary_h100.json",
    "l3_1x": "results/ckks/receipt_cheddar_l23_l3_1xh100_d8.json.gz",
    # Security estimates of the chains.
    "sec_main": "results/ckks/security_estimate_bootparam_40_l18_stc_first_h192_d8_targeted.json",
    "sec_encap": "results/ckks/security_estimate_bootparam_40_l18_stc_first_h192_d8_encapsulation_targeted.json",
    "sec_old": "results/ckks/security_estimate_bootparam_40_l18_stc_first_h192_targeted.json",
    # Ablations.
    "gap": "results/final/ablation_p3_exact_ops.json",
    "normfree": "results/final/normfree_results.json",
    # Data.
    "manifest": "results/data/corpus_manifest.json",
    "dedup": "results/data/dedup_report.json",
    "nebius": "results/data/nebius_receipt.json",
    # Spend: one line per Modal training and eval job.
    "ledger": "results/gate/modal_ledger.jsonl",
    # The pilot's block dimensions (the hidden size the slot layout pads).
    "pilot": "results/ckks/receipt_p1c-baseline-rerun-gpu.json",
}
# (label, file relative to the repo root, assignment whose quoted value is the pin)
SOURCE_PINS = [
    ("Halo base_commit", "competition/submission.yaml", "base_commit"),
    ("Cheddar commit", "competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py", "CHEDDAR_COMMIT"),
    ("HEonGPU commit", "competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py", "HEONGPU_COMMIT"),
]

METRICS = {
    "composite_fhe_accuracy": ("Composite", "%", True),
    "gsm8k_acc": ("GSM8K", "%", True),
    "arc_challenge_acc": ("ARC-Challenge", "%", True),
    "ifeval_strict_acc": ("IFEval strict", "%", True),
    "fresh_prereg_acc": ("fresh_eval_v1", "%", True),
    "wikitext103_ppl": ("WikiText-103 ppl", "", False),
}
# Arm-name prefix -> (series, legend name, short name, CSS class). The post-trained model leads every chart.
SERIES = {
    "halo": ("halo", "Post-trained (this submission)", "Post-trained", "s1"),
    "028bf61e": ("ref", "v1 custom-loop prototype", "v1 prototype", "s3"),
    "base": ("base", "Base model", "Base", "s2"),
}
# Plain names for the three nested circuits (files circuits/p1.json, p2.json, p3.json), and short chart labels.
CIRCUIT_NAMES = {
    "p1": "norms-and-decays partial-polynomial",
    "p2": "activations partial-polynomial",
    "p3": "full polynomial",
}
CIRCUIT_TAGS = {"p1": "norms + decays", "p2": "+ activations", "p3": "full"}
GAP_ARM_NAMES = {
    "exact_mamba_decay": "Mamba-2 decay",
    "exact_mamba_norm": "Mamba gated norms",
    "exact_norm": "block norms",
    "exact_acts": "ReLU² and SiLU",
    "exact_attn": "attention softmax",
}
MODEL_DOCS_DIR = "agent-docs/models"


class Candidate(NamedTuple):
    """A Halo-supported model weighed against Nemotron-3-Nano-4B. Every number in its text must appear in its doc."""

    name: str
    doc: str  # file under MODEL_DOCS_DIR
    layers: str
    mlp: str
    moe: bool
    experts: int | None = None  # routed experts per MoE layer, when the doc states it
    top_k: int | None = None  # experts a token uses in plaintext, when the doc states it


CANDIDATES = [
    Candidate("Nemotron 3.5 Lightning 30B-A3B", "nemotron-h.md", "52 layers: 23 Mamba-2, 23 MoE, 6 attention",
              "gateless experts + 1 shared, hidden 2688", True, 128, 6),
    Candidate("Nemotron 3.5 Super VL 120B-A12B", "nemotron-h.md", "88 layers: 40 Mamba-2, 40 MoE, 8 attention",
              "gateless experts + 1 shared, hidden 4096", True, 512, 22),
    Candidate("GPT-OSS-20B", "gpt-oss.md", "attention with sinks, RoPE",
              "clamped SwiGLU experts (2 per rank at EP=16)", True, 32),
    Candidate("Gemma 4 26B-A4B", "gemma4.md", "sliding and global attention, RoPE; 30 MoE layers",
              "tanh-GeGLU experts + a dense GeGLU MLP per layer", True),
    Candidate("Mistral Small 4 119B", "mistral4.md", "MLA attention, YaRN RoPE",
              "SwiGLU experts + 1 shared", True, 128, 4),
    Candidate("Muse Spark Open 816B-A42B", "muse-spark.md", "62 MoE layers", "experts, no shared, hidden 8192", True, 256, 8),
    Candidate("Ministral 3 8B", "ministral3.md", "GQA attention in every layer, YaRN RoPE", "SwiGLU", False),
    Candidate("Gemma 4 E2B / E4B", "gemma4.md", "sliding and global attention, RoPE", "tanh-GeGLU", False),
    Candidate("Muse Glimmer 30B", "muse-glimmer.md",
              "52 attention layers: 3 of every 4 sliding-window with RoPE, 13 NoPE", "SwiGLU", False),
]

NORMFREE_SCENARIOS = {
    "attention": "static attention pre-norms",
    "mlp": "static MLP pre-norms",
    "mamba": "static Mamba pre-norms",
    "pre_norms": "all static pre-norms",
    "group": "static Mamba group norms",
    "pre_norms+group": "pre-norms + group norms",
}


# ---------------------------------------------------------------------------------------------------------------
# Loading


def _read(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix == ".gz" else raw


def _parse(path: Path) -> Any:
    raw = _read(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def load_receipts(package_dir: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Read every receipt the page needs; raises FileNotFoundError naming the first one missing."""
    data, sources = {}, []
    for key, rel in RECEIPTS.items():
        path = package_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"receipt {rel} is missing under {package_dir}; rerun the job that writes it")
        data[key] = _parse(path)
        sources.append(
            {"path": f"competition/fhe_nemotron/{rel}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    data["model_docs"] = {}
    for doc in sorted({c.doc for c in CANDIDATES}):
        rel = f"{MODEL_DOCS_DIR}/{doc}"
        raw = (REPO_DIR / rel).read_bytes()
        data["model_docs"][doc] = raw.decode("utf-8")
        sources.append({"path": rel, "sha256": hashlib.sha256(raw).hexdigest()})
    return data, sources


def resolve_source_pins(repo_dir: Path) -> list[dict[str, str]]:
    pins = []
    for label, rel, name in SOURCE_PINS:
        match = re.search(rf'^{name}\s*[:=]\s*"([0-9a-f]{{40}})"', (repo_dir / rel).read_text(encoding="utf-8"), re.M)
        if match is None:
            raise ValueError(f"{rel} has no 40-hex {name} assignment")
        pins.append({"label": label, "value": match.group(1), "source": rel})
    return pins


# ---------------------------------------------------------------------------------------------------------------
# Formatting


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _pm(mean: float | None, std: float | None, digits: int = 1) -> str:
    if mean is None:
        return "undefined"
    return _fmt(mean, digits) if std is None else f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def _sci(value: float, digits: int = 1) -> str:
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _short(sha: str) -> str:
    return sha[:8]


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    raw = (hi - lo) / count
    step = 10 ** math.floor(math.log10(raw))
    step *= next(m for m in (1, 2, 2.5, 5, 10) if raw <= step * m)
    first = math.floor(lo / step) * step
    return [round(first + i * step, 10) for i in range(int(math.ceil((hi - first) / step)) + 1)]


class Scale:
    def __init__(self, domain: tuple[float, float], extent: tuple[float, float], log: bool = False):
        self.log = log
        self.d0, self.d1 = (math.log10(d) for d in domain) if log else domain
        self.r0, self.r1 = extent

    def __call__(self, value: float) -> float:
        v = math.log10(value) if self.log else value
        return self.r0 + (v - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)


def _tip(*lines: str) -> str:
    return _esc("\n".join(lines))


def _mark(tip: str, body: str) -> str:
    """A focusable chart mark; the page script turns its <title> into the styled tooltip."""
    return f'<g class="mark" tabindex="0"><title>{tip}</title>{body}</g>'


def _svg_open(width: int, height: int, label: str) -> str:
    return f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{_esc(label)}">'


def _log_axis(out: list[str], y: Scale, lo: int, hi: int, left: float, right: float) -> None:
    for e in range(lo, hi + 1):
        out.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{y(10.0**e):.1f}" y2="{y(10.0**e):.1f}"/>')
        out.append(f'<text class="tick" x="{left - 8}" y="{y(10.0**e) + 4:.1f}" text-anchor="end">1e{e}</text>')


def _decades(values: list[float]) -> tuple[int, int]:
    return math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))


def _path(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(points))


def _row_open(lead: bool) -> str:
    return '<tr class="lead">' if lead else "<tr>"


def _security_bits(estimate: dict[str, Any]) -> float:
    """The targeted estimate of the parameter set's own key (reference rows excluded)."""
    own = [
        v
        for k, v in estimate["lambda_log2_min_over_attacks"].items()
        if "(targeted)" in k and not k.startswith("reference")
    ]
    return min(own)


# ---------------------------------------------------------------------------------------------------------------
# Accuracy against CKKS depth


def resolve_arms(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    """Every arm of the 3-seed eval as (series, circuit) rows; circuit None means stock ops."""
    rows = []
    for name, arm in evaluation["arms"].items():
        prefix, _, mode = name.rpartition("_")
        series, legend, short, cls = SERIES[prefix]
        rows.append(
            {
                "arm": name,
                "series": series,
                "legend": legend,
                "cls": cls,
                "label": f"{short}, " + ("stock ops" if mode == "stock" else f"{CIRCUIT_NAMES[mode]} circuit"),
                "circuit": None if mode == "stock" else mode,
                "seeds": arm["seeds"],
                # Seeds whose perplexity is finite; a non-finite window leaves a seed's perplexity undefined.
                "ppl_seeds": [int(s) for s, v in arm["per_seed"]["wikitext103_ppl"].items() if v is not None],
                "mean": arm["mean"],
                "std": arm["std"],
                "levels": arm["ckks_levels"],
                "refreshes": arm["refreshes_per_token"],
                "nonfinite_windows": arm["nonfinite_ppl_windows"],
                "circuit_sha256": arm["circuit_sha256"],
            }
        )
    return rows


def render_pareto_svg(arms: list[dict[str, Any]], metric: str) -> str:
    """One metric against CKKS levels: circuit arms with ±std bars, stock-op arms as reference bands."""
    width, height, left, right, top, bottom = 760, 430, 58, 230, 24, 52
    label, unit, _ = METRICS[metric]
    points = [a for a in arms if a["circuit"] and a["mean"].get(metric) is not None]
    refs = [a for a in arms if not a["circuit"] and a["series"] != "ref" and a["mean"].get(metric) is not None]
    skipped = [a["label"] for a in arms if a["circuit"] and a["mean"].get(metric) is None]
    if not points:
        return f'<p class="note">No circuit has a finite {_esc(label)} value.</p>'

    def spread(row: dict[str, Any]) -> tuple[float, float]:
        mean, std = row["mean"][metric], row["std"].get(metric) or 0.0
        return mean - std, mean + std

    yticks = _nice_ticks(
        min(v for r in points + refs for v in spread(r)), max(v for r in points + refs for v in spread(r))
    )
    xs = [p["levels"] for p in points]
    xticks = _nice_ticks(min(xs) - 40, max(xs) + 40)
    x = Scale((xticks[0], xticks[-1]), (left, width - right))
    y = Scale((yticks[0], yticks[-1]), (height - bottom, top))
    out = [_svg_open(width, height, f"{label} against CKKS levels per token")]
    for t in yticks:
        out.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>')
        out.append(f'<text class="tick" x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for t in xticks:
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{height - bottom + 18}" text-anchor="middle">{t:g}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}"/>')
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 10}" text-anchor="middle">'
        "CKKS levels per token (polynomial ops kept)</text>"
    )
    out.append(
        f'<text class="axis-label" transform="translate(14 {(top + height - bottom) / 2}) rotate(-90)" '
        f'text-anchor="middle">{_esc(label)}{" (%)" if unit == "%" else ""}</text>'
    )
    label_y = 0.0
    for ref in sorted(refs, key=lambda a: a["mean"][metric], reverse=True):
        mean, std = ref["mean"][metric], ref["std"].get(metric)
        label_y = max(y(mean), label_y + 20)
        tip = _tip(
            ref["label"],
            f"{label}: {_pm(mean, std, 2)} (seeds {','.join(map(str, ref['seeds']))})",
            "stock ops: not CKKS-evaluable",
        )
        band = (
            (
                f'<rect class="band {ref["cls"]}" x="{left}" width="{width - right - left}" y="{y(mean + std):.1f}" '
                f'height="{y(mean - std) - y(mean + std):.1f}"/>'
            )
            if std
            else ""
        )
        out.append(
            _mark(
                tip,
                band + f'<line class="ref {ref["cls"]}" x1="{left}" x2="{width - right}" y1="{y(mean):.1f}" '
                f'y2="{y(mean):.1f}"/><line class="{ref["cls"]}" x1="{width - right}" x2="{width - right + 18}" '
                f'y1="{y(mean):.1f}" y2="{label_y:.1f}"/>'
                f'<text class="direct" x="{width - right + 23}" y="{label_y + 4:.1f}">'
                f"{_esc(ref['legend'].split(' (')[0])}, stock ops</text>",
            )
        )
    dodge = {"halo": 0, "ref": 9, "base": -9}
    for p in points:
        mean, std = p["mean"][metric], p["std"].get(metric)
        cx, cy = x(p["levels"]) + dodge[p["series"]], y(mean)
        n = len(p["ppl_seeds"] if metric == "wikitext103_ppl" else p["seeds"])
        windows = sum(p["nonfinite_windows"].values())
        tip = _tip(
            p["label"],
            f"{label}: {_pm(mean, std, 2)}  (n={n} seed{'s' if n != 1 else ''})",
            f"{p['levels']} levels, {p['refreshes']} refreshes/token",
            f"non-finite WikiText windows: {windows}" if windows else "no non-finite WikiText window",
        )
        body = ""
        if std:
            y0, y1 = y(mean - std), y(mean + std)
            body += (
                f'<line class="err {p["cls"]}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y0:.1f}" y2="{y1:.1f}"/>'
                f'<line class="err {p["cls"]}" x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y0:.1f}" y2="{y0:.1f}"/>'
                f'<line class="err {p["cls"]}" x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y1:.1f}" y2="{y1:.1f}"/>'
            )
        body += f'<circle class="dot {p["cls"]}{" hollow" if n == 1 else ""}" cx="{cx:.1f}" cy="{cy:.1f}" r="{6 if p["series"] == "halo" else 4.5}"/>'
        if p["series"] == "halo":
            body += f'<text class="direct strong" x="{cx + 11:.1f}" y="{cy + 4:.1f}">{CIRCUIT_TAGS[p["circuit"]]}</text>'
        out.append(_mark(tip, body))
    out.append("</svg>")
    if skipped:
        out.append(
            f'<p class="note">Not plotted, undefined on this metric (a non-finite window): {_esc("; ".join(skipped))}.</p>'
        )
    return "".join(out)


def _accuracy_cell(arm: dict[str, Any], metric: str) -> str:
    digits = 2 if metric == "wikitext103_ppl" else 1
    value = _pm(arm["mean"].get(metric), arm["std"].get(metric) or None, digits)
    if metric == "wikitext103_ppl" and arm["mean"].get(metric) is not None and arm["ppl_seeds"] != arm["seeds"]:
        value += f" (seed{'s' if len(arm['ppl_seeds']) > 1 else ''} {','.join(map(str, arm['ppl_seeds']))})"
    return f'<td class="num">{value}</td>'


ACCURACY_SETTINGS = [
    # (circuit, heading, paired-delta key in the eval receipt)
    ("p3", "Full polynomial CKKS circuit ({layers}/{layers} layers, {levels} levels)", "halo_p3_vs_base_p3"),
    ("stock", "Standard PyTorch ops (plaintext ceiling)", "halo_stock_vs_base_stock"),
]


def _delta_cell(delta: dict[str, Any] | None, digits: int) -> str:
    if delta is None or delta.get("mean_delta") is None:
        return '<td class="num">-</td>'
    std = delta.get("std_delta")
    return f'<td class="num">{_signed(delta["mean_delta"], digits)}{f" ± {std:.{digits}f}" if std else ""}</td>'


def render_accuracy_table(evaluation: dict[str, Any], arms: list[dict[str, Any]], layers: int) -> str:
    """Base against the post-trained model, under the full polynomial circuit and under stock ops."""
    head = "".join(f'<th class="num">{_esc(METRICS[m][0])}</th>' for m in METRICS)
    body = []
    for circuit, heading, paired_key in ACCURACY_SETTINGS:
        base, post = _arm(arms, f"base_{circuit}"), _arm(arms, f"halo_{circuit}")
        title = heading.format(layers=layers, levels=f"{post['levels']:,}" if post["levels"] else "")
        body.append(f'<tr class="total"><th colspan="{len(METRICS) + 1}">{_esc(title)}</th></tr>')
        for arm, name, lead in ((base, "Base", False), (post, "Post-trained", circuit == "p3")):
            body.append(
                f"{_row_open(lead)}<td>{name}</td>" + "".join(_accuracy_cell(arm, m) for m in METRICS) + "</tr>"
            )
        paired = evaluation["paired"][paired_key]["metrics"]
        body.append(
            '<tr><td class="muted">paired Δ</td>' + "".join(_delta_cell(paired.get(m), 2 if m == "wikitext103_ppl" else 1) for m in METRICS) + "</tr>"
        )
    return f'<table><thead><tr><th>Model</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


# ---------------------------------------------------------------------------------------------------------------
# Why this model: the other Halo models against the CKKS constraints


def _expert_cell(c: Candidate) -> str:
    if not c.moe:
        return "dense"
    if c.experts and c.top_k:
        return f"{c.top_k} of {c.experts} → all {c.experts} ({c.experts / c.top_k:.0f}×)"
    if c.experts:
        return f"top-k of {c.experts} → all {c.experts}"
    return "top-k → all experts"


def render_candidates_table(data: dict[str, Any], layers: list[dict[str, Any]], hidden: int) -> str:
    """Nemotron-3-Nano-4B from the receipts, the other Halo models from their agent-docs pages.

    The build fails when a number in a candidate's row is absent from the doc it cites.
    """
    problems = []
    for c in CANDIDATES:
        doc = data["model_docs"][c.doc]
        text = f"{c.layers} {c.mlp} {c.experts or ''} {c.top_k or ''}"
        missing = [n for n in CITED_NUMBER.findall(text) if n not in doc and n.replace(",", "") not in doc]
        if missing:
            problems.append(f"{c.name}: {missing} not in {MODEL_DOCS_DIR}/{c.doc}")
    if problems:
        raise ValueError("candidate model facts without a doc:\n  " + "\n  ".join(problems))
    counts = Counter(r["type"] for r in layers)
    rows = [
        '<tr class="lead"><td>Nemotron-3-Nano-4B (this project)</td><td>receipts</td>'
        f"<td>{len(layers)} layers: {counts['mamba']} Mamba-2, {counts['mlp']} MLP, {counts['attention']} NoPE attention</td>"
        f"<td>ungated ReLU², hidden {hidden:,}</td><td>dense</td></tr>"
    ]
    rows += [
        f"<tr><td>{_esc(c.name)}</td><td><code>{_esc(c.doc)}</code></td><td>{_esc(c.layers)}</td>"
        f"<td>{_esc(c.mlp)}</td><td>{_esc(_expert_cell(c))}</td></tr>"
        for c in CANDIDATES
    ]
    return (
        "<table><thead><tr><th>Model</th><th>Source</th><th>Token mixing</th><th>MLP</th>"
        "<th>Expert FFNs per token: plaintext → oblivious</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


# ---------------------------------------------------------------------------------------------------------------
# Latency progression


def _chain_labels(data: dict[str, Any]) -> dict[str, str]:
    main = data["sec_main"]
    return {
        "heongpu": "HEonGPU sec128 preset, h=192 (not run through the estimator)",
        "d8": f"Cheddar h=192, dnum 8, log PQ {main['log_pq']:.1f}: ≤{_security_bits(main):.1f} bits",
    }


def _from_stack(receipt: dict[str, Any], tokens_per_refresh: int) -> dict[str, float]:
    stack = receipt["stack"]
    return {
        "online_s": stack["online_total_s"],
        "s": stack["online_total_s"] + stack["state_refresh"]["total_s"] / tokens_per_refresh,
    }


def _cheddar_tokens_per_refresh(demo: dict[str, Any]) -> int:
    """The refresh cadence the 92-step encrypted decode measured (state refreshed after steps 9, 19, ...)."""
    after = demo["summary"]["state_refresh_after_steps"]
    gaps = {b - a for a, b in pairwise(after)}
    if len(gaps) != 1:
        raise ValueError(f"the encrypted decode's refreshes are not evenly spaced: {after}")
    return gaps.pop()


LatencyResolver = Callable[[dict[str, Any], dict[str, int]], dict[str, float]]


class LatencySpec(NamedTuple):
    """One latency row: what ran, its receipt, and how to read its per-user online and refresh-included seconds."""

    key: str
    name: str
    circuit: str
    weights: str
    chain: str  # key of _chain_labels
    library: str
    gpus: int
    users: int
    receipt: str  # key of RECEIPTS
    resolve: LatencyResolver


def _batched(d: dict[str, Any]) -> dict[str, Any]:
    return d["speed"]["batched"]["overnight_8x_h100_b8_d8"]


LATENCY_ROWS = [
    LatencySpec(
        "day1",
        "Initial naive baseline, 1× H100",
        "smaller pilot circuit, summed per layer",
        "pilot circuit",
        "heongpu",
        "HEonGPU",
        1,
        1,
        "day1",
        lambda d, c: {
            "online_s": d["day1"]["progression"][0]["online_s_per_token"],
            "s": d["day1"]["progression"][0]["online_s_per_token_incl_state_refresh"],
        },
    ),
    LatencySpec(
        "l3_1x",
        "Final optimized, 1× H100",
        "full polynomial, 42 layers",
        "v1 prototype",
        "d8",
        "Cheddar",
        1,
        1,
        "l3_1x",
        lambda d, c: _from_stack(d["l3_1x"], c["cheddar"]),
    ),
    LatencySpec(
        "halo_8x",
        "Final 8× H100, single user",
        "full polynomial, 42 layers",
        "Post-trained",
        "d8",
        "Cheddar",
        8,
        1,
        "ckks",
        lambda d, c: {
            "online_s": d["ckks"]["single_token_8x_h100"]["warm_s_per_token"],
            "s": d["ckks"]["single_token_8x_h100"]["warm_s_per_token_with_refresh"],
        },
    ),
    LatencySpec(
        "b8_8x",
        "Final 8× H100, 8 users per ciphertext",
        "full polynomial, 42 layers",
        "v1 prototype",
        "d8",
        "Cheddar",
        8,
        8,
        "speed",
        # Every user in the batch waits for the whole batch: per-user latency is the batch time.
        lambda d, c: {
            "online_s": _batched(d)["online_s_per_batch"],
            "s": _batched(d)["s_per_token_amortized_with_refresh"] * _batched(d)["lanes"],
        },
    ),
]


def resolve_latency_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-user seconds per token, online and with the Mamba state refresh amortized, and the throughput they give."""
    cadence = {"cheddar": _cheddar_tokens_per_refresh(data["demo"])}
    chains = _chain_labels(data)
    rows = []
    for spec in LATENCY_ROWS:
        row = {
            "key": spec.key,
            "name": spec.name,
            "circuit": spec.circuit,
            "weights": spec.weights,
            "chain": chains[spec.chain],
            "security": "HEonGPU sec128 preset" if spec.chain == "heongpu" else f"≤{_security_bits(data['sec_main']):.1f} bits",
            "library": spec.library,
            "gpus": spec.gpus,
            "users": spec.users,
            "receipt": RECEIPTS[spec.receipt],
            **spec.resolve(data, cadence),
        }
        users = spec.users
        row.update(
            user_tok_s=1 / row["s"],
            user_tok_s_online=1 / row["online_s"],
            agg_tok_s=users / row["s"],
            agg_tok_s_online=users / row["online_s"],
            amortized_s=row["s"] / users,
            amortized_online_s=row["online_s"] / users,
        )
        rows.append(row)
    if (lanes := _batched(data)["lanes"]) != LATENCY_ROWS[-1].users:
        raise ValueError(f"the batched receipt packs {lanes} users, not {LATENCY_ROWS[-1].users}")
    return rows


def render_latency_svg(rows: list[dict[str, Any]]) -> str:
    width, row_h, left, right, top = 760, 40, 250, 140, 12
    height = top + row_h * len(rows) + 42
    lo, hi = _decades([r["amortized_s"] for r in rows] + [r["s"] for r in rows])
    x = Scale((10.0**lo, 10.0**hi), (left, width - right), log=True)
    out = [_svg_open(width, height, "Per-user seconds per token by configuration, log scale")]
    axis_y = top + row_h * len(rows)
    for t in (m * 10.0**e for e in range(lo, hi + 1) for m in (1, 2, 5)):
        if t <= 10.0**hi:
            out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{axis_y}"/>')
            out.append(f'<text class="tick" x="{x(t):.1f}" y="{axis_y + 16}" text-anchor="middle">{t:g}</text>')
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 4}" text-anchor="middle">'
        "seconds per token per user, Mamba state refresh amortized (log scale)</text>"
    )
    for i, r in enumerate(rows):
        y0, bar_h = top + i * row_h + 7, row_h - 14
        lead = r["weights"] == "Post-trained"
        cls = "s1" if lead else ("s3" if r["library"] == "Cheddar" else "s4")
        batch = r["users"] > 1
        tip = _tip(
            r["name"],
            f"{r['library']}, {r['circuit']}, {r['weights']} weights",
            r["chain"],
            f"per user: {r['online_s']:.2f} s online, {r['s']:.2f} s with state refresh "
            f"({r['user_tok_s_online']:.3f} / {r['user_tok_s']:.3f} tok/s)",
            *(
                [f"aggregate over {r['users']} users: {r['agg_tok_s_online']:.3f} / {r['agg_tok_s']:.3f} tok/s "
                 f"({r['amortized_online_s']:.2f} / {r['amortized_s']:.2f} s/token amortized)"]
                if batch
                else []
            ),
        )
        body = (
            f'<text class="label{" strong" if lead else ""}" x="{left - 10}" y="{y0 + bar_h / 2 + 4:.1f}" '
            f'text-anchor="end">{_esc(r["name"])}</text>'
            f'<rect class="bar {cls}" x="{left}" y="{y0}" width="{x(r["s"]) - left:.1f}" height="{bar_h}" rx="3"/>'
        )
        if batch:
            body += (
                f'<rect fill="url(#hatch)" x="{left}" y="{y0}" width="{x(r["amortized_s"]) - left:.1f}" '
                f'height="{bar_h}" rx="3"/>'
            )
        value = f"{r['s']:.2f} s" + (f" per user · {r['amortized_s']:.2f} s amortized" if batch else "")
        body += (
            f'<text class="value{" strong" if lead else ""}" x="{x(r["s"]) + 8:.1f}" y="{y0 + bar_h / 2 + 4:.1f}">'
            f"{value}</text>"
        )
        out.append(_mark(tip, body))
    out.append(
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line class="hatch" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>'
    )
    out.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{axis_y}"/></svg>')
    return "".join(out)


def render_latency_table(rows: list[dict[str, Any]]) -> str:
    def pair(a: float, b: float, digits: int) -> str:
        return f"{a:.{digits}f} / {b:.{digits}f}"

    body = "".join(
        f"{_row_open(r['weights'] == 'Post-trained')}<td>{_esc(r['name'])}</td><td>{_esc(r['circuit'])}</td>"
        f"<td>{_esc(r['weights'])}</td><td>{_esc(r['security'])}</td>"
        f'<td class="num">{pair(r["online_s"], r["s"], 2)}</td>'
        f'<td class="num">{pair(r["user_tok_s_online"], r["user_tok_s"], 3)}</td>'
        f'<td class="num">{pair(r["agg_tok_s_online"], r["agg_tok_s"], 3)}</td></tr>'
        for r in rows
    )
    return (
        "<table><thead><tr><th>Configuration</th><th>Circuit</th><th>Weights</th><th>Security</th>"
        '<th class="num">Per-user latency (s)<br>online / + refresh</th>'
        '<th class="num">Per-user tok/s<br>online / + refresh</th>'
        '<th class="num">Aggregate tok/s<br>online / + refresh</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def render_latency_receipts(rows: list[dict[str, Any]]) -> str:
    return "; ".join(f"{_esc(r['name'])}: <code>{_esc(Path(r['receipt']).name)}</code>" for r in rows)


# ---------------------------------------------------------------------------------------------------------------
# Per-layer error of the post-trained 42-layer run


def resolve_layer_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    def errors(receipt: dict[str, Any]) -> dict[int, dict[str, float]]:
        return {layer["layer_index"]: layer["errors_vs_pytorch_student"] for layer in receipt["stack"]["layers"]}

    ref, exact = errors(data["run42_ref"]), errors(data["exact42_ref"])
    rows = []
    for layer in data["run42"]["stack"]["layers"]:
        i, err = layer["layer_index"], layer["errors_vs_pytorch_student"]
        rows.append(
            {
                "layer": i,
                "type": layer["block_type"],
                "rel_l2": err["relative_l2_error"],
                "max_abs": err["max_abs_error"],
                "ref_max_abs": err["ref_max_abs"],
                "ref028_rel_l2": ref[i]["relative_l2_error"],
                "exact028_rel_l2": exact[i]["relative_l2_error"],
                "passed": layer["passed"],
                "latency_s": layer["latency_s"]["online"],
                "bootstraps": layer["gpu"]["online"]["ops"]["bootstraps"],
            }
        )
    return rows


def render_layer_svg(rows: list[dict[str, Any]], tolerance: float) -> str:
    width, height, left, right, top, bottom = 760, 380, 64, 24, 20, 74
    values = [r[k] for r in rows for k in ("rel_l2", "ref028_rel_l2", "exact028_rel_l2")] + [tolerance]
    lo, hi = _decades(values)
    x = Scale((0, len(rows) - 1), (left + 8, width - right - 8))
    y = Scale((10.0**lo, 10.0**hi), (height - bottom, top), log=True)
    out = [_svg_open(width, height, f"Per-layer relative L2 error, layers 0 to {len(rows) - 1}")]
    _log_axis(out, y, lo, hi, left, width - right)
    out.append(f'<line class="tol" x1="{left}" x2="{width - right}" y1="{y(tolerance):.1f}" y2="{y(tolerance):.1f}"/>')
    for key, cls in (("exact028_rel_l2", "s2 dashed"), ("ref028_rel_l2", "s3"), ("rel_l2", "s1")):
        out.append(f'<path class="line {cls}" d="{_path([(x(r["layer"]), y(r[key])) for r in rows])}"/>')
    glyph = {"mamba": "M", "mlp": "–", "attention": "A"}
    for r in rows:
        cx = x(r["layer"])
        tip = _tip(
            f"layer {r['layer']} ({r['type']}): {'within' if r['passed'] else 'over'} the 1e-4 rule",
            f"post-trained, 8× H100: {_sci(r['rel_l2'])}",
            f"v1 prototype, 8× H100: {_sci(r['ref028_rel_l2'])}",
            f"v1 prototype, exact-arithmetic stand-in: {_sci(r['exact028_rel_l2'])}",
            f"GPU 0 {r['latency_s']:.3f} s, {r['bootstraps']} bootstraps",
        )
        body = (
            f'<rect class="hit" x="{cx - 7:.1f}" y="{top}" width="14" height="{height - bottom - top}"/>'
            f'<circle class="dot s1" cx="{cx:.1f}" cy="{y(r["rel_l2"]):.1f}" r="3.5"/>'
            f'<text class="glyph" x="{cx:.1f}" y="{height - bottom + 16}" text-anchor="middle">{glyph.get(r["type"], "?")}</text>'
        )
        if r["layer"] % 5 == 0:
            body += (
                f'<text class="tick" x="{cx:.1f}" y="{height - bottom + 32}" text-anchor="middle">{r["layer"]}</text>'
            )
        out.append(_mark(tip, body))
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 14}" text-anchor="middle">'
        "layer (M Mamba-2, – ReLU² MLP, A attention)</text>"
    )
    out.append(
        f'<text class="axis-label" transform="translate(16 {(top + height - bottom) / 2}) rotate(-90)" '
        'text-anchor="middle">relative L2 vs PyTorch</text></svg>'
    )
    return "".join(out)


def render_layer_table(rows: list[dict[str, Any]]) -> str:
    body = "".join(
        f'<tr><td class="num">{r["layer"]}</td><td>{r["type"]}</td><td class="num">{_sci(r["rel_l2"])}</td>'
        f'<td class="num">{_sci(r["ref028_rel_l2"])}</td><td class="num">{_sci(r["exact028_rel_l2"])}</td>'
        f'<td class="num">{_sci(r["max_abs"])}</td><td class="num">{r["ref_max_abs"]:.3g}</td>'
        f'<td class="num">{r["latency_s"]:.3f}</td><td class="num">{r["bootstraps"]}</td><td>{"yes" if r["passed"] else "no"}</td></tr>'
        for r in rows
    )
    return (
        '<table><thead><tr><th class="num">Layer</th><th>Type</th><th class="num">rel L2, post-trained</th>'
        '<th class="num">rel L2, v1 prototype</th><th class="num">rel L2, exact (v1 prototype)</th><th class="num">max abs</th>'
        '<th class="num">output max abs</th><th class="num">GPU 0 s</th><th class="num">boots</th><th>≤ 1e-4</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def render_next_token(data: dict[str, Any]) -> str:
    nt = data["run42"]["stack"]["next_token"]
    toks = "".join(
        f"<code>{_esc(repr(t)[1:-1] if t.strip() else '(space)')}</code>" for t in nt["top5"]["decrypted_tokens"]
    )
    return (
        '<ul class="facts">'
        f"<li>Decrypted top-5, in order: {toks}</li>"
        f"<li>PyTorch full-polynomial chain: {'the same five, same order' if nt['top5']['same_order'] else 'different order'}. "
        f"Its top-1 margin is {nt['top1_logit_margin_pytorch']:.3f} logits.</li></ul>"
    )


# ---------------------------------------------------------------------------------------------------------------
# The 92-step encrypted decode


def resolve_demo_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    floor = {s["step"]: s for s in data["demo_standin"]["steps"]}
    return [
        {
            "step": s["step"],
            "phase": s["phase"],
            "token": s["decrypted_token"],
            "top1": s["top1_agree"],
            "top5": s["top5_same_order"],
            "kl": s["kl_div"],
            "layer41": s["layer41_rel_l2"],
            "floor_kl": floor[s["step"]]["kl_div"],
            "floor_layer41": floor[s["step"]]["layer41_rel_l2"],
            "refreshed": s["state_refreshed"],
            "wall_s": s["step_wall_s"],
            "margin": s["pytorch_top1_margin"],
        }
        for s in data["demo"]["steps"]
    ]


def render_demo_svg(rows: list[dict[str, Any]], metric: str) -> str:
    width, height, left, right, top, bottom = 760, 340, 64, 24, 24, 56
    floor_key = f"floor_{metric}"
    values = [r[k] for r in rows for k in (metric, floor_key) if r[k] > 0]
    lo, hi = _decades(values)
    x = Scale((0, len(rows) - 1), (left + 6, width - right - 6))
    y = Scale((10.0**lo, 10.0**hi), (height - bottom, top), log=True)
    name = "KL, PyTorch to decrypted" if metric == "kl" else "layer-41 rel L2"
    out = [_svg_open(width, height, f"Encrypted decode: {name} per step")]
    first_gen = next(r["step"] for r in rows if r["phase"] != "prefill")
    out.append(
        f'<rect class="shade" x="{x(first_gen) - 3:.1f}" y="{top}" width="{width - right - x(first_gen) + 3:.1f}" height="{height - bottom - top}"/>'
    )
    out.append(f'<text class="direct" x="{x(first_gen) + 4:.1f}" y="{top - 7}">generated</text>')
    out.append(f'<text class="direct" x="{left + 8}" y="{top - 7}">encrypted prefill</text>')
    _log_axis(out, y, lo, hi, left, width - right)
    for r in rows:
        if r["refreshed"]:
            out.append(
                f'<line class="refresh" x1="{x(r["step"]) - 3:.1f}" x2="{x(r["step"]) - 3:.1f}" y1="{top}" y2="{height - bottom}"/>'
            )
    for key, cls in ((floor_key, "s2 dashed"), (metric, "s1")):
        out.append(f'<path class="line {cls}" d="{_path([(x(r["step"]), y(r[key])) for r in rows if r[key] > 0])}"/>')
    for r in rows:
        if r[metric] <= 0:
            continue
        cx = x(r["step"])
        tip = _tip(
            f"step {r['step']} ({r['phase']}): {repr(r['token'])}",
            f"top-1 {'matches' if r['top1'] else 'differs'}, top-5 {'same order' if r['top5'] else 'differs'}",
            f"{name}: {_sci(r[metric])} (stand-in {_sci(r[floor_key])})",
            f"PyTorch top-1 margin {r['margin']:.3f}; step wall {r['wall_s']:.2f} s"
            + ("; state refreshed" if r["refreshed"] else ""),
        )
        out.append(
            _mark(
                tip,
                f'<rect class="hit" x="{cx - 3.5:.1f}" y="{top}" width="7" height="{height - bottom - top}"/>'
                f'<circle class="dot s1 small" cx="{cx:.1f}" cy="{y(r[metric]):.1f}" r="2.5"/>',
            )
        )
    for t in range(0, len(rows), 10):
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{height - bottom + 16}" text-anchor="middle">{t}</text>')
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 12}" text-anchor="middle">'
        "encrypted step (vertical lines: SSM state refreshed before the step)</text>"
    )
    out.append(
        f'<text class="axis-label" transform="translate(16 {(top + height - bottom) / 2}) rotate(-90)" '
        f'text-anchor="middle">{name}</text></svg>'
    )
    return "".join(out)


def render_demo_transcript(data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """The prompt, then each generated token as decrypted, underlined by whether it matches PyTorch's top-1."""
    gen = "".join(
        f'<span class="{"ok" if r["top1"] else "bad"}">{_esc(r["token"])}</span>'
        for r in rows
        if r["phase"] != "prefill"
    )
    prompt = _esc(data["ckks"]["demo2_8x_h100"]["prompt"])
    return f'<blockquote class="prompt">{prompt}</blockquote><p class="decoded">{gen}</p>'


def _measured_table(rows: list[tuple[str, str]]) -> str:
    body = "".join(f'<tr><td>{label}</td><td class="num">{value}</td></tr>' for label, value in rows)
    return f'<table class="measurements"><thead><tr><th>Metric</th><th class="num">Measured</th></tr></thead><tbody>{body}</tbody></table>'


def render_demo_table(data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    demo, gpus = data["ckks"]["demo2_8x_h100"], data["ckks"]["single_token_8x_h100"]["gpus"]
    tight = min(rows, key=lambda r: r["margin"])
    ranges = demo["refresh_ranges"]
    return _measured_table(
        [
            (
                "Top-1 match: prefill / generated / total",
                f"{demo['prefill_match']} / {demo['gen_match']} / <strong>{demo['total_match']}</strong>",
            ),
            ("Top-5 in the same order", f"<strong>{demo['top5_same_order']}</strong>"),
            (
                "SSM-state refreshes under encryption",
                f"{demo['refreshes']}, {demo['mean_state_refresh_s']:.2f} s each on {gpus} GPUs",
            ),
            (
                "Mean step, refreshes included",
                f"{demo['mean_s_per_token']:.3f} s/token ({demo['mean_tok_per_s']:.3f} tok/s)",
            ),
            (
                "KL, PyTorch to decrypted: median / max",
                f"{_sci(demo['median_kl'])} / {_sci(demo['max_kl'], 2)} (step {demo['argmax_kl_step']})",
            ),
            (
                "Smallest PyTorch top-1 margin",
                f"{demo['min_pytorch_top1_margin']:.3f} (step {tight['step']}), decrypted "
                + ("correctly" if tight["top1"] else "wrongly"),
            ),
            (
                "Refresh ranges",
                f"from the {_esc(ranges['source'])} prompts with a {ranges['margin']}× margin; the test prompt peaks at "
                f"{ranges['largest_trajectory_over_calibration']:.2f}× the calibration maximum",
            ),
        ]
    )


def render_demo_intro(data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    demo, gpus = data["ckks"]["demo2_8x_h100"], data["ckks"]["single_token_8x_h100"]["gpus"]
    prefill = sum(r["phase"] == "prefill" for r in rows)
    gen = len(rows) - prefill
    encrypted_prompt = demo["chat_tokens"] - demo["public_prefix"]
    return _esc(
        f"The submitted model answers a word problem under encryption on {gpus}× H100. Of the {demo['chat_tokens']} "
        f"chat tokens, the client encrypts the state of the {demo['public_prefix']} public chat-template tokens, and "
        f"the other {encrypted_prompt} enter the circuit encrypted: {prefill} teacher-forced prefill steps, then a "
        f"generation step that takes the last prompt token and emits the first answer token, then {gen - 1} more "
        f"generation steps, for {len(rows)} encrypted steps and {gen} generated tokens. The SSM state is refreshed "
        f"under encryption every {_cheddar_tokens_per_refresh(data['demo'])} steps."
    )


def render_demo_text(data: dict[str, Any]) -> str:
    demo, standin = data["ckks"]["demo2_8x_h100"], data["ckks"]["demo2_plaintext_standin"]
    same = demo["decrypted_text"] == demo["pytorch_p3_chain_text"] == demo["circuit_student_text"]
    return _esc(
        f"The plaintext stand-in of the same verifier matched {standin['total_match']} first, with max KL "
        f"{_sci(standin['max_kl'])}. The decrypted text "
        + (
            "equals the PyTorch full-polynomial chain's and the HF-generate full-polynomial student's word for word."
            if same
            else "differs from the PyTorch full-polynomial chain's or the HF-generate full-polynomial student's."
        )
    )


# ---------------------------------------------------------------------------------------------------------------
# Where the time goes, ablations, security


def render_time_split(data: dict[str, Any], layers: list[dict[str, Any]]) -> tuple[str, str, str]:
    """GPU 0's warm-token phases as one stacked bar (with legend), its caption note, and bootstraps per block type."""
    st = data["ckks"]["single_token_8x_h100"]
    wall = st["gpu0_wall_s"]
    parts = [
        ("bootstraps", wall["bootstrap_s"], "s1", "k1"),
        ("activations, norms, attention", wall["gpu0_only_s"] - wall["bootstrap_s"], "s3", "k3"),
        ("waiting on peers' matvecs", wall["matvec_s"], "s2", "k2"),
        ("sharded Mamba scan", wall["scan_s"], "s4", "k4"),
    ]
    width, left, right, bar_y, bar_h = 760, 10, 10, 30, 30
    total = sum(v for _, v, _, _ in parts)
    x = Scale((0, total), (left, width - right))
    out = [_svg_open(width, 74, "Where GPU 0's time goes in one 8x H100 token")]
    acc = 0.0
    for label, value, cls, _ in parts:
        x0, x1 = x(acc), x(acc + value)
        out.append(
            _mark(
                _tip(label, f"{value:.2f} s of {wall['eval_s']:.2f} s GPU-0 eval"),
                f'<rect class="bar {cls}" x="{x0:.1f}" y="{bar_y}" width="{x1 - x0 - 1:.1f}" height="{bar_h}"/>'
                f'<text class="inbar" x="{x0 + 6:.1f}" y="{bar_y + bar_h / 2 + 4:.1f}">{value:.2f} s</text>',
            )
        )
        acc += value
    out.append(
        f'<text class="axis-label" x="{left}" y="{bar_y - 10}">GPU 0, one warm token: {total:.2f} s of phases, '
        f"{wall['eval_s']:.2f} s eval wall</text></svg>"
    )
    out.append(
        '<div class="legend">'
        + "".join(f'<span class="{k}">{_esc(label)}</span>' for label, _, _, k in parts)
        + "</div>"
    )
    note = (
        f"{st['bootstraps']} bootstraps per token at {st['bootstrap_ms_mean']:.2f} ms each: "
        f"{st['bootstrap_device_s']:.2f} s, all on GPU 0."
    )
    boots, counts = _bootstraps_by_type(layers), Counter(r["type"] for r in layers)
    rows = "".join(
        f'<tr><td>{t}</td><td class="num">{counts[t]}</td><td class="num">{boots[t]}</td>'
        f'<td class="num">{boots[t] / counts[t]:.1f}</td></tr>'
        for t in ("mamba", "mlp", "attention")
    )
    table = (
        '<table><thead><tr><th>Block type</th><th class="num">layers</th><th class="num">bootstraps</th>'
        f'<th class="num">per layer</th></tr></thead><tbody>{rows}<tr class="total"><th>total</th>'
        f'<td class="num">{len(layers)}</td><td class="num">{sum(boots.values())}</td><td class="num">-</td></tr>'
        "</tbody></table>"
    )
    return "".join(out), _esc(note), table


def _bootstraps_by_type(layers: list[dict[str, Any]]) -> Counter:
    boots: Counter = Counter()
    for r in layers:
        boots[r["type"]] += r["bootstraps"]
    return boots


def render_boot_text(data: dict[str, Any], layers: list[dict[str, Any]]) -> str:
    st, boots = data["ckks"]["single_token_8x_h100"], _bootstraps_by_type(layers)
    return _esc(
        f"Each token runs {st['bootstraps']} bootstraps: Mamba blocks {boots['mamba']}, MLP blocks {boots['mlp']} and "
        f"attention blocks {boots['attention']}. They take {st['bootstrap_device_s']:.2f} of the "
        f"{st['warm_s_per_token']:.2f} s, all on GPU 0."
    )


def render_single_token_table(data: dict[str, Any], layers: list[dict[str, Any]]) -> str:
    st, nt = data["ckks"]["single_token_8x_h100"], data["run42"]["stack"]["next_token"]
    last = layers[-1]
    top1 = nt["top5"]["decrypted_tokens"][0]
    order = "in the same order as" if nt["top5"]["same_order"] else "in a different order from"
    return _measured_table(
        [
            (
                f"One warm token, {len(layers)} layers, {st['gpus']}× H100",
                f"{st['warm_s_per_token']:.3f} s (cold {st['cold_s_per_token']:.3f} s)",
            ),
            (
                f"SSM state refresh ({st['state_refresh_bootstraps']} bootstraps over {st['gpus']} GPUs), every "
                f"{_cheddar_tokens_per_refresh(data['demo'])} tokens",
                f"{st['state_refresh_s']:.3f} s",
            ),
            (
                "Bootstraps per token",
                f"{st['bootstraps']} × {st['bootstrap_ms_mean']:.2f} ms = {st['bootstrap_device_s']:.3f} s, all on GPU 0",
            ),
            (
                f"Layers passing the per-block rule (max abs or rel L2 below {_sci(data['run42']['tolerance_max_abs'])})",
                f"{st['layers_passed']} of {st['layers']}",
            ),
            (
                f"Layer-{last['layer']} rel L2",
                f"{_sci(last['rel_l2'], 2)} (the v1 prototype's exact-arithmetic stand-in, same prompt: "
                f"{_sci(last['exact028_rel_l2'], 2)})",
            ),
            ("Next token", f"<code>{_esc(repr(top1)[1:-1])}</code>, top-5 {order} PyTorch"),
            ("KL, PyTorch to decrypted", _sci(nt["kl_pytorch_to_decrypted"])),
        ]
    )


def render_layer_text(data: dict[str, Any], layers: list[dict[str, Any]]) -> str:
    spread = data["ckks"]["single_token_8x_h100"]["per_layer_rel_l2"]
    final = data["ckks"]["single_token_8x_h100"]["final_layer_errors"]
    return _esc(
        f"The error does not compound: rel L2 stays between {_sci(spread['min'])} and {_sci(spread['max'])} across all "
        f"{len(layers)} layers while the residual stream grows to a max abs of {final['ref_max_abs']:.0f}."
    )

def render_gap_table(gap: dict[str, Any]) -> str:
    arms = gap["arms"]
    base, stock = arms["p3_all"], arms["stock"]
    rows = [
        f'<tr><td>all 42 layers polynomial</td><td class="num">{base["gsm8k_acc"]:.1f}</td>'
        f'<td class="num">{base["arc_challenge_acc"]:.1f}</td><td class="num">{base["wikitext103_ppl"]:.3f}</td><td class="num">0%</td></tr>'
    ]
    best = max(GAP_ARM_NAMES, key=lambda k: arms[k]["recovery_pct_of_p3_to_stock_gap"]["mean_gsm8k_arc"])
    for key, label in GAP_ARM_NAMES.items():
        a = arms[key]
        rec = a["recovery_pct_of_p3_to_stock_gap"]
        rows.append(
            f'{_row_open(key == best)}<td>{_esc(label)} held exact</td><td class="num">{a["gsm8k_acc"]:.1f}</td><td class="num">{a["arc_challenge_acc"]:.1f}</td>'
            f'<td class="num">{a["wikitext103_ppl"]:.3f}</td>'
            f'<td class="num">{round(rec["mean_gsm8k_arc"])}% / {round(rec["wikitext103_ppl"])}%</td></tr>'
        )
    rows.append(
        f'<tr><td>stock ops</td><td class="num">{stock["gsm8k_acc"]:.1f}</td><td class="num">{stock["arc_challenge_acc"]:.1f}</td>'
        f'<td class="num">{stock["wikitext103_ppl"]:.3f}</td><td class="num">100%</td></tr>'
    )
    run = gap["run"]
    return (
        f'<p class="note">v1 prototype ({_esc(run["model"])}@{_short(run["revision"])}), seed {run["seed"]}, full polynomial circuit '
        f"{_short(run['circuit']['file_sha256'])}; recovery = share of the full-polynomial-to-stock gap closed.</p>"
        '<table><thead><tr><th>Arm</th><th class="num">GSM8K</th><th class="num">ARC-C</th><th class="num">WikiText ppl</th>'
        f'<th class="num">gap closed: GSM8K+ARC / ppl</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def render_normfree_table(normfree: dict[str, Any]) -> str:
    model = normfree["bootstrap_model"]
    receipt = model["receipt"]
    rows = [
        f'<tr><td>measured (v1 prototype, 8× H100)</td><td class="num">{receipt["bootstraps"]}</td>'
        f'<td class="num">{receipt["with_refresh_s_per_token"]:.2f}</td></tr>'
    ]
    for key, label in NORMFREE_SCENARIOS.items():
        s = model["scenarios"][key]
        rows.append(
            f'<tr><td>{_esc(label)}</td><td class="num">{s["bootstraps"]}</td><td class="num">{s["with_refresh_s_per_token"]:.2f}</td></tr>'
        )
    verdict = normfree["verdict"]
    return (
        '<table><thead><tr><th>Static (degree-0) norms, modeled</th><th class="num">bootstraps</th>'
        f'<th class="num">s/token with refresh</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
        f'<p class="note">Measured verdict: static pre-norms {_esc(verdict["static_pre_norms"].split(":")[0])}, static '
        f"group norms a {_esc(verdict['static_group_norms'].split(':')[0])} "
        f"({verdict['bootstraps']['eliminated']} bootstraps removed, not yet run encrypted).</p>"
    )


def render_security_table(data: dict[str, Any]) -> str:
    main, encap, old = data["sec_main"], data["sec_encap"], data["sec_old"]
    attacks = main["results"][0]["attacks"]
    estimator = main["results"][0]["estimator_commit"]
    finite = {k: v["rop_log2"] for k, v in attacks.items() if math.isfinite(v["rop_log2"])}
    rows = [
        (
            "main key, dnum 8 (every post-trained receipt)",
            f"log PQ {main['log_pq']:.1f}, h = {main['dense_hamming_weight']}",
            f"≤{_security_bits(main):.1f}",
        ),
        (
            f"encapsulation key, h = {encap['results'][0]['h']}",
            f"log Q'P' {encap['log_q_short_base']:.1f}",
            f"{_security_bits(encap):.1f}",
        ),
        (
            "main key, inherited dnum 6 chain (earlier Cheddar receipts)",
            f"log PQ {old['log_pq']:.1f}, h = {old['dense_hamming_weight']}",
            f"{_security_bits(old):.1f}",
        ),
    ]
    body = "".join(f'<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td class="num">{c}</td></tr>' for a, b, c in rows)
    per_attack = ", ".join(f"{k} {v:.1f}" for k, v in finite.items())
    return (
        '<table><thead><tr><th>Key</th><th>Modulus</th><th class="num">bits</th></tr></thead>'
        f'<tbody>{body}</tbody></table><p class="note">lattice-estimator {_short(estimator)}, targeted attacks on the main key: '
        f"{_esc(per_attack)}.</p>"
    )


# ---------------------------------------------------------------------------------------------------------------
# Abstract, results prose, corpus, pins, spend


def _arm(arms: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(a for a in arms if a["arm"] == name)


def _signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _base_p3_text(base_p3: dict[str, Any], metric: str) -> str:
    seeds = ",".join(map(str, base_p3["seeds"]))
    if len(base_p3["seeds"]) == 1:
        return f"{_fmt(base_p3['mean'][metric])} (seed {seeds} only)"
    return f"{_pm(base_p3['mean'][metric], base_p3['std'][metric])} (seeds {seeds})"


def resolve_stock_ops_fields(evaluation: dict[str, Any]) -> dict[str, str]:
    """The stock-ops comparison against base: the tasks that stay close, and IFEval over all items and per subsample."""
    check = evaluation["halo_check_4"]
    close = {m: v for m, v in check.items() if m != "ifeval_strict_acc"}
    sub = check["ifeval_strict_acc"]
    every = evaluation["ifeval_screen"]["arms"]["halo_native"]["all"]
    return {
        "STOCK_CLOSE_GAP": f"{max(abs(v['mean_delta']) for v in close.values()):.1f}",
        "STOCK_CLOSE_TASKS": _esc(_listed([METRICS[m][0] for m in close])),
        "IFEVAL_ALL_DELTA": _signed(every["delta_vs_base"]),
        "IFEVAL_ALL_N": str(every["n"]),
        "IFEVAL_ALL_P": f"{every['sign_test_p']:.3f}",
        "IFEVAL_SUB_DELTA": f"{_signed(sub['mean_delta'])} ± {sub['std_delta']:.1f}",
        "IFEVAL_SUB_P": f"{sub['sign_test_p']:.3f}",
    }


def render_abstract(data: dict[str, Any], arms: list[dict[str, Any]], layers: int) -> str:
    metric = "composite_fhe_accuracy"
    p3, base_p3 = _arm(arms, "halo_p3"), _arm(arms, "base_p3")
    stock, base_stock = _arm(arms, "halo_stock"), _arm(arms, "base_stock")
    paired = data["eval"]["paired"]["halo_p3_vs_base_p3"]["metrics"][metric]
    st, demo = data["ckks"]["single_token_8x_h100"], data["ckks"]["demo2_8x_h100"]
    nt = data["run42"]["stack"]["next_token"]
    top5 = "matches the PyTorch reference in order" if nt["top5"]["same_order"] else "differs from the PyTorch reference"
    return _esc(
        f"I post-train {data['eval']['reference']['base']['id']} inside Halo so that all {layers} of its layers run "
        f"end to end under CKKS homomorphic encryption: one training run lifts composite accuracy under the "
        f"all-polynomial circuit from {_fmt(base_p3['mean'][metric])} to {_fmt(p3['mean'][metric])} "
        f"({_signed(paired['mean_delta'])} points), one token through all {st['layers']} layers takes "
        f"{st['warm_s_per_token']:.2f} s on {st['gpus']}× H100 ({st['warm_s_per_token_with_refresh']:.2f} s with the "
        f"Mamba state refresh), and a live {demo['steps']}-step encrypted decode matches the plaintext run of the same "
        f"circuit at {demo['total_match']} on top-1. A stock language model cannot do this, because CKKS evaluates only "
        "additions and multiplications, so every nonlinear op must become a fixed polynomial. Substituting such "
        f"polynomials into the base model drops its composite accuracy from "
        f"{_pm(base_stock['mean'][metric], base_stock['std'][metric])} with stock ops to "
        f"{_base_p3_text(base_p3, metric)} under the all-polynomial circuit, which leaves no exact op in any of its "
        f"{layers} layers. I extend Halo's distillation trainer so the model stays accurate as that circuit. Scored on "
        f"{len(p3['seeds'])} evaluation subsamples, it reaches "
        f"{_pm(p3['mean'][metric], p3['std'][metric])} composite under the full polynomial circuit "
        f"({p3['levels']:,} CKKS levels per token), {_signed(paired['mean_delta'])} ± {paired['std_delta']:.1f} points "
        "over the base model on the same items, and keeps "
        f"{_pm(stock['mean'][metric], stock['std'][metric])} with stock ops. The encrypted runs use an estimated "
        f"≤{_security_bits(data['sec_main']):.1f}-bit security, and the single token's decrypted top-5 {top5} at KL "
        f"{_sci(nt['kl_pytorch_to_decrypted'])}. The live decode also matches on top-5 order at "
        f"{demo['top5_same_order']}."
    )


def render_scope(data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """What the headline gain and the encrypted decode do and do not establish."""
    metric = "composite_fhe_accuracy"
    paired = data["eval"]["paired"]["halo_p3_vs_base_p3"]["metrics"][metric]
    demo = data["ckks"]["demo2_8x_h100"]
    prefill = sum(r["phase"] == "prefill" for r in rows)
    return (
        f"The {_signed(paired['mean_delta'])}-point benchmark gain measures plaintext execution of the fixed full "
        "polynomial circuit, calibrated on the post-trained model and applied identically to both models (base "
        "self-calibration was tested on the partial-polynomial stages only). The encrypted verifier establishes "
        f"{demo['total_match']} decision-level parity on one {len(rows)}-step trajectory ({prefill} prefill + "
        f"{len(rows) - prefill} generated tokens); benchmark-wide encrypted accuracy remains unmeasured."
    )


def render_teaser(data: dict[str, Any], arms: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    """The hairline strip under the front matter: three headline numbers and the decrypted answer."""
    metric = "composite_fhe_accuracy"
    p3, base_p3 = _arm(arms, "halo_p3"), _arm(arms, "base_p3")
    paired = data["eval"]["paired"]["halo_p3_vs_base_p3"]["metrics"][metric]
    st, demo = data["ckks"]["single_token_8x_h100"], data["ckks"]["demo2_8x_h100"]
    if demo["total_match"] != demo["top5_same_order"]:
        raise ValueError(f"teaser claims top-1 and top-5 agree: {demo['total_match']} vs {demo['top5_same_order']}")
    layers = st["layers"]
    prefill = sum(r["phase"] == "prefill" for r in rows)
    generated = "".join(r["token"] for r in rows if r["phase"] != "prefill")
    answer = " ".join(re.sub(r"<\|[^|]*\|>", "", generated).split())  # drop chat-template specials like <|im_end|>
    cells = [
        (
            f"{_fmt(base_p3['mean'][metric])} → {_fmt(p3['mean'][metric])}",
            f"{_signed(paired['mean_delta'])} pts",
            f"All-polynomial accuracy across all {layers} layers",
        ),
        (
            f"{st['warm_s_per_token']:.2f} s / tok",
            f"{st['warm_s_per_token_with_refresh']:.2f} s w/ refresh",
            f"Encrypted {layers}-layer inference on {st['gpus']}× H100 (≤{_security_bits(data['sec_main']):.1f}-bit)",
        ),
        (demo["total_match"], None, "Exact top-1 &amp; top-5 encrypted decode match"),
    ]
    stats = "".join(
        f'<div><p class="jp-num">{_esc(big)}{f" <span>({_esc(small)})</span>" if small else ""}</p>'
        f'<p class="jp-cap">{cap}</p></div>'
        for big, small, cap in cells
    )
    preview = (
        f'<p class="jp-preview"><i>Encrypted decode preview:</i> “{_esc(answer)}” <span>({prefill} encrypted prefill '
        f"+ {len(rows) - prefill} encrypted generation steps, {_esc(demo['total_match'])} exact match. "
        '<a class="xref" href="#fig-transcript">Jump to live transcript ↓</a>)</span></p>'
    )
    return f'<div class="jp-teaser" aria-label="Key results"><div class="jp-stats">{stats}</div>{preview}</div>'


def render_ppl_text(evaluation: dict[str, Any], arms: list[dict[str, Any]]) -> str:
    def ppl(name: str) -> str:
        arm = _arm(arms, name)
        return _pm(arm["mean"]["wikitext103_ppl"], arm["std"]["wikitext103_ppl"], 2)

    circuits = [a for a in arms if a["series"] == "halo" and a["circuit"]]
    complete = [a for a in circuits if a["ppl_seeds"] == a["seeds"]]
    partial = [a for a in circuits if a["ppl_seeds"] != a["seeds"]]
    text = (
        f"WikiText-103 perplexity is {ppl('base_stock')} for base and {ppl('halo_stock')} for the post-trained model with "
        "stock ops" + "".join(f", {ppl(a['arm'])} under the {CIRCUIT_NAMES[a['circuit']]} circuit" for a in complete) + "."
    )
    groups: dict[str, list[str]] = {}
    for a in partial:
        per_seed = evaluation["arms"][a["arm"]]["per_seed"]["wikitext103_ppl"]
        bad = [s for s, n in a["nonfinite_windows"].items() if n]
        windows = sum(a["nonfinite_windows"].values())
        finite = _listed([f"{per_seed[str(s)]:.2f}" for s in a["ppl_seeds"]]) if a["ppl_seeds"] else "none"
        clause = (
            f"{windows} non-finite window{'s' if windows != 1 else ''} at seed{'s' if len(bad) != 1 else ''} "
            f"{','.join(bad)} leave{'s' if windows == 1 else ''} that perplexity undefined; the finite seeds give {finite}"
        )
        groups.setdefault(clause, []).append(CIRCUIT_NAMES[a["circuit"]])
    text += "".join(f" Under the {_listed(names)} circuit{'s' if len(names) > 1 else ''}, {clause}." for clause, names in groups.items())
    return _esc(text)


def render_circuit_cost(arms: list[dict[str, Any]]) -> str:
    metric = "composite_fhe_accuracy"
    stock = _arm(arms, "halo_stock")["mean"][metric]
    costs = [stock - a["mean"][metric] for a in arms if a["series"] == "halo" and a["circuit"]]
    return f"{min(costs):.1f} to {max(costs):.1f}"


def render_latency_text(data: dict[str, Any], latency: list[dict[str, Any]]) -> str:
    rows = {r["key"]: r for r in latency}
    pilot, one, batch, halo = rows["day1"], rows["l3_1x"], rows["b8_8x"], rows["halo_8x"]
    ref = data["speed"]["b1"]["overnight_8x_h100_d8"]
    lanes = _batched(data)
    agree = lanes["all_lanes_top1_agree"] and lanes["all_lanes_top5_same_order"]
    return _esc(
        f"On one H100 the full {len(data['run42']['stack']['layers'])}-layer circuit takes {one['s']:.2f} s/token "
        f"({one['online_s']:.2f} s online), measured on the v1 prototype's weights. The post-trained weights ran on "
        f"{halo['gpus']}× H100 only: {halo['online_s']:.2f} s online and {halo['s']:.2f} s with the state refresh "
        f"amortized. The pilot's {pilot['s']:.1f} s is a smaller circuit on {pilot['library']}, summed per layer, a "
        f"starting point rather than a like-for-like baseline. With {batch['users']} users in one ciphertext, each user "
        f"waits {batch['online_s']:.2f} s for a token ({batch['user_tok_s_online']:.3f} tok/s per user), while the batch "
        f"delivers {batch['agg_tok_s_online']:.3f} tok/s across all {batch['users']} users, "
        f"{batch['amortized_online_s']:.2f} s per token amortized; "
        + ("every lane decrypts its own top-1 with the top-5 in order." if agree else "not every lane matched.")
        + f" The post-trained {halo['gpus']}× token is {halo['online_s'] - ref['online_s_per_token']:.2f} s slower "
        f"online than the v1 prototype's {ref['online_s_per_token']:.2f} s on the same chain."
    )


def render_gap_text(gap: dict[str, Any]) -> str:
    arms = gap["arms"]

    def recovery(key: str) -> dict[str, float]:
        return arms[key]["recovery_pct_of_p3_to_stock_gap"]

    best = max(GAP_ARM_NAMES, key=lambda k: recovery(k)["mean_gsm8k_arc"])
    rest = max(recovery(k)["mean_gsm8k_arc"] for k in GAP_ARM_NAMES if k != best)
    return _esc(
        f"Holding only the {GAP_ARM_NAMES[best]} exact closes {round(recovery(best)['mean_gsm8k_arc'])}% of the "
        f"GSM8K+ARC gap and {round(recovery(best)['wikitext103_ppl'])}% of the ppl gap; every other family closes at "
        f"most {round(rest)}% of the GSM8K+ARC gap (seed {gap['run']['seed']})."
    )


def _kv_table(rows: list[tuple[str, str]]) -> str:
    return (
        '<table class="kv"><tbody>'
        + "".join(f"<tr><th>{_esc(k)}</th><td>{v}</td></tr>" for k, v in rows)
        + "</tbody></table>"
    )


def render_corpus_table(data: dict[str, Any]) -> str:
    manifest, dedup = data["manifest"], data["dedup"]
    removed_by = ", ".join(f"{v} {k}" for k, v in dedup["pass1_remove"]["contamination_by_eval_source"].items())
    return _kv_table(
        [
            (
                "Rows",
                f"{manifest['total_rows']:,} ({', '.join(f'{k} {v["rows"]:,}' for k, v in manifest['splits'].items())})",
            ),
            ("Sources", ", ".join(f"{k} {v:,}" for k, v in manifest["rows_by_source_group"].items())),
            (
                "Teacher answers",
                ", ".join(
                    f"{k.split(':', 1)[1]} {v:,}"
                    for k, v in manifest["rows_by_generator"].items()
                    if k.startswith("nebius:")
                ),
            ),
            ("Audited against", ", ".join(f"{k} ({v['item_count']:,})" for k, v in dedup["benchmarks"].items())),
            (
                "Removed before release",
                f"{dedup['pass1_remove']['counts']['removed_contaminated']} rows by 13-gram match ({removed_by})",
            ),
            (
                "Final re-audit",
                "; ".join(
                    f"{s}: {r['exact_overlaps']} exact, {r['ngram13_overlaps']} 13-gram, {r['jaccard_overlaps']} Jaccard"
                    for s, r in dedup["final_reaudit"].items()
                )
                + f"; train/calib row-hash overlap {dedup['train_calib_row_hash_overlap']}",
            ),
        ]
    )


def render_pins_table(data: dict[str, Any], pins: list[dict[str, str]]) -> str:
    evaluation, manifest, dedup = data["eval"], data["manifest"], data["dedup"]
    halo, base = evaluation["halo_native"], evaluation["reference"]["base"]
    rows = [
        ("Base model", f"<code>{_esc(base['id'])}@{base['revision']}</code>"),
        ("Post-trained weights", f"<code>{_esc(halo['repo'])}@{halo['weights_commit']}</code>"),
        ("Post-trained circuits", f"<code>{_esc(halo['repo'])}@{halo['circuits_commit']}</code>"),
        ("Full polynomial circuit, circuits/p3.json (sha256)", f"<code>{data['ckks']['model']['circuit_sha256']}</code>"),
        ("Distillation dataset", f"<code>{_esc(manifest['hf']['repo_id'])}@{manifest['hf']['revision_sha']}</code>"),
        (
            "fresh_eval_v1 (normalized sha256)",
            f"<code>{dedup['benchmarks']['fresh_eval_v1']['normalized_sha256']}</code>",
        ),
    ] + [(p["label"], f'<code>{p["value"]}</code> <span class="muted">({_esc(p["source"])})</span>') for p in pins]
    return _kv_table(rows)


def render_modal_ledger(ledger: list[dict[str, Any]]) -> str:
    usd = sum(job["est_cost_usd"] for job in ledger if job.get("est_cost_usd") is not None)
    return f"${usd:.2f} over {len(ledger)} job launches, estimated from client wall time"


# Modal encrypted-verification spend by report (besides the post-trained receipts in the CKKS summary).
MODAL_CKKS_USD = [
    ("verifier speed rounds", 22.70, "results/ckks/OVERNIGHT_SPEED_H100.md"),
    ("", 19.60, "results/ckks/TURBO_H100.md"),
    ("encrypted decode", 7.61, "results/ckks/DEMO_V2_H100.md"),
    ("multi-token decode", 4.54, "results/ckks/MULTITOKEN_DEMO_H100.md"),
    ("closing verification", 4.35, "results/ckks/FINAL_PUSH_PHASE1.md"),
]


def _checked_items(items: list[tuple[str, float, str]], package_dir: Path) -> str:
    parts = []
    for label, usd, rel in items:
        if f"${usd:.2f}" not in _read(package_dir / rel).decode("utf-8"):
            raise ValueError(f"spend item {label or usd!r}: ${usd:.2f} not found in {rel}")
        parts.append(f"{label} ${usd:.2f}" if label else f"${usd:.2f}")
    return re.sub(r"\$(\d+\.\d\d), \$", r"$\1 and $", ", ".join(parts))


def render_modal_spend(data: dict[str, Any], package_dir: Path) -> str:
    """Modal's itemized spend: the training/eval ledger, then encrypted verification per report, and the total."""
    ledger = sum(job["est_cost_usd"] for job in data["ledger"] if job.get("est_cost_usd") is not None)
    receipts = data["ckks"]["modal_spend_usd"]["total"]
    ckks = receipts + sum(usd for _, usd, _ in MODAL_CKKS_USD)
    return _esc(
        f"about ${ledger + ckks:.0f} in all: training and evaluation {render_modal_ledger(data['ledger'])}; encrypted "
        f"verification ${ckks:.2f}, itemized per report: post-trained receipts ${receipts:.2f}, "
        + _checked_items(MODAL_CKKS_USD, package_dir)
    )


# Hugging Face Jobs spend, one item per job group; each "$amount" must appear in the report it cites.
HF_JOBS_USD = [
    ("smoke", 1.18, "results/halo_native/SUMMARY.md"),
    ("2,000-step training", 14.67, "results/halo_native/FULL_RUN_REPORT.md"),
    ("calibration + 3-seed eval + IFEval screen", 8.53, "results/halo_native/FULL_RUN_REPORT.md"),
    ("two failed starts", 0.02, "results/halo_native/FULL_RUN_REPORT.md"),
    ("", 0.16, "results/halo_native/FULL_RUN_REPORT.md"),
    ("base full-polynomial 3-seed eval", 2.43, "results/halo_native/FULL_RUN_REPORT.md"),
    ("clean-clone Halo 1.3.1 audit", 1.37, "results/final/AUDIT_PREFLIGHT.md"),
]


def render_hf_spend(package_dir: Path) -> str:
    """The itemized HF Jobs spend and its total; fails if an item's amount is missing from its report."""
    total = sum(usd for _, usd, _ in HF_JOBS_USD)
    return _esc(f"${total:.2f}: " + _checked_items(HF_JOBS_USD, package_dir))


def render_nebius_spend(nebius: dict[str, Any]) -> str:
    return _esc(
        f"${nebius['totals']['estimated_usd']:.2f} of a ${nebius['cap_usd']:.0f} cap; "
        f"{nebius['totals']['requests']:,} requests ({nebius['pricing_basis']})"
    )


# ---------------------------------------------------------------------------------------------------------------
# Disclosures


def _base_circuit_disclosure(source: dict[str, str], base_p3: dict[str, Any], base_p1: dict[str, Any]) -> str:
    """Which circuit file each base row ran, and at which seeds when they differ."""
    groups: dict[str, list[str]] = {}
    for c, src in source.items():
        groups.setdefault(src, []).append(CIRCUIT_NAMES[c])
    files = {src: "files" if len(cs) > 1 else "file" for src, cs in groups.items()}
    names = {"halo": "the post-trained model's calibration",
             "028bf61e": f"the v1 prototype's circuit {files.get('028bf61e')} of the same recipe",
             "other": f"circuit {files.get('other')} matching neither the post-trained nor the v1 prototype's calibration"}
    def listed(cs: list[str]) -> str:
        return cs[0] if len(cs) == 1 else ", ".join(cs[:-1]) + " and " + cs[-1]

    def seeds_of(arm: dict[str, Any]) -> str:
        return ("seed " if len(arm["seeds"]) == 1 else "seeds ") + ",".join(map(str, arm["seeds"]))

    text = "; ".join(f"base under the {listed(cs)} circuit{'s' if len(cs) > 1 else ''} ran {names[src]}" for src, cs in groups.items())
    seeds = "" if base_p3["seeds"] == base_p1["seeds"] else (
        f" Base under the full polynomial circuit ran {seeds_of(base_p3)}, under the partial-polynomial circuits "
        f"{seeds_of(base_p1)}."
    )
    return text[0].upper() + text[1:] + "." + seeds


def resolve_disclosures(
    data: dict[str, Any], arms: list[dict[str, Any]], layers: list[dict[str, Any]], latency: list[dict[str, Any]]
) -> list[str]:
    st, demo = data["ckks"]["single_token_8x_h100"], data["demo"]
    encap_h = data["sec_encap"]["results"][0]["h"]
    chat = demo["prompt"]["chat_text"]
    prefix_text = chat[: chat.index("<|im_start|>user")]  # the empty system turn: the public prefix
    floor41 = next(r for r in layers if r["layer"] == 41)
    check = data["eval"]["halo_check_4"]
    screen = data["eval"]["ifeval_screen"]["arms"]
    halo_all, ref_all = screen["halo_native"]["all"], screen["028bf61e (round 3 screen)"]["all"]
    windows = {a["arm"]: {s: n for s, n in a["nonfinite_windows"].items() if n} for a in arms if a["series"] == "halo"}
    window_text = "; ".join(
        f"{_arm(arms, k)['label']}: {sum(v.values())} at seed {','.join(v)}" for k, v in windows.items() if v
    )
    circuit_source = {
        c: "halo"
        if _arm(arms, f"base_{c}")["circuit_sha256"] == _arm(arms, f"halo_{c}")["circuit_sha256"]
        else "028bf61e"
        if _arm(arms, f"base_{c}")["circuit_sha256"] == _arm(arms, f"028bf61e_{c}")["circuit_sha256"]
        else "other"
        for c in CIRCUIT_NAMES
    }
    base_p3, base_p1 = _arm(arms, "base_p3"), _arm(arms, "base_p1")
    passed = sum(r["passed"] for r in layers)
    under_rel = sum(r["rel_l2"] < data["run42"]["tolerance_max_abs"] for r in layers)
    single_prompt = data["run42"]["stack"]["layers"][0]["input"]["prompt_tokens"]
    ifeval = check["ifeval_strict_acc"]
    out = [
        f"Security: estimated ≤{_security_bits(data['sec_main']):.1f} bits (lattice-estimator, MATZOV; MITM hybrids not run on "
        f"main key; h={encap_h} encapsulation key estimated {_security_bits(data['sec_encap']):.1f} bits; Cheddar test-only "
        "randomness; secret key in-process for verification).",
        f"Client side: the {demo['prompt']['public_prefix']}-token public chat-template prefix ({prefix_text!r}) is encrypted "
        "by the client from public state; token embedding, and the final norm and lm_head after decryption, run on the client.",
        f"Per-layer parity: {passed}/{len(layers)} layers pass the per-block rule (max abs or rel L2 below 1e-4) against "
        f"the PyTorch full-polynomial reference, {under_rel}/{len(layers)} on rel L2 alone. Layer 41 is {floor41['rel_l2']:.2e} rel L2, "
        f"against {floor41['exact028_rel_l2']:.2e} for the exact-arithmetic (fp32) stand-in on "
        "the v1 prototype's fixtures of the same prompt (no stand-in was run for the post-trained weights). The "
        f"decision-level checks lead: the encrypted decode matches {data['ckks']['demo2_8x_h100']['total_match']} on "
        f"top-1 and {data['ckks']['demo2_8x_h100']['top5_same_order']} on top-5 order, and the single token's KL is "
        f"{_sci(st['next_token']['kl_pytorch_to_decrypted'])}.",
        "IFEval is a reimplementation without the language-detection check.",
        f"With stock ops the post-trained model trails base on IFEval by {_signed(ifeval['mean_delta'])} ± "
        f"{ifeval['std_delta']:.1f} points on the three evaluation subsamples ({ifeval['gained']} items gained, "
        f"{ifeval['lost']} lost, two-sided exact sign test p = {ifeval['sign_test_p']:.3f}), more than my internal 3-point threshold for the "
        f"general regression check. Over all {halo_all['n']} gradable items the gap is {_signed(halo_all['delta_vs_base'])} "
        f"(p = {halo_all['sign_test_p']:.2f}); the v1 prototype's is {_signed(ref_all['delta_vs_base'])} "
        f"(p = {ref_all['sign_test_p']:.2f}).",
        f"Non-finite WikiText windows for the post-trained model: {window_text or 'none'}. A non-finite window makes "
        "that subsample's perplexity undefined.",
        _base_circuit_disclosure(circuit_source, base_p3, base_p1),
        "The latency rows mix circuits, weights and chains: the pilot is a smaller circuit on HEonGPU summed per layer, "
        f"the 1× row and the {next(r for r in latency if r['key'] == 'b8_8x')['users']}-user row use the v1 "
        "prototype's weights, and only the 8× single-user row and the encrypted decode use the submitted weights.",
        f"The encrypted receipts cover one {single_prompt}-token prompt (single token) and one "
        f"{demo['prompt']['tokens']}-token prompt (encrypted decode). Weights are plaintext to the server.",
    ]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Assembly


def _tabs(prefix: str, items: list[tuple[str, str, str]]) -> tuple[str, str]:
    tabs, panes = [], []
    for i, (key, label, body) in enumerate(items):
        tabs.append(
            f'<button type="button" role="tab" id="{prefix}-{key}-tab" aria-selected="{"true" if i == 0 else "false"}" '
            f'tabindex="{0 if i == 0 else -1}" aria-controls="{prefix}-{key}">{_esc(label)}</button>'
        )
        panes.append(
            f'<div class="pane" role="tabpanel" aria-labelledby="{prefix}-{key}-tab" '
            f'id="{prefix}-{key}"{"" if i == 0 else " hidden"}>{body}</div>'
        )
    return "".join(tabs), "".join(panes)


def build_page(
    template: str, data: dict[str, Any], pins: list[dict[str, str]], sources: list[dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    arms = resolve_arms(data["eval"])
    latency = resolve_latency_rows(data)
    layers = resolve_layer_rows(data)
    demo_rows = resolve_demo_rows(data)
    tolerance = data["run42"]["tolerance_max_abs"]
    pareto_tabs, pareto_panes = _tabs(
        "pareto",
        [
            (
                m,
                label,
                f'<p class="note">{_esc(label)}, {"higher" if higher else "lower"} is better. Mean ± sample std over seeds.</p>'
                + render_pareto_svg([a for a in arms if a["series"] != "ref"], m),
            )
            for m, (label, _, higher) in METRICS.items()
        ],
    )
    demo_tabs, demo_panes = _tabs(
        "demo",
        [
            ("kl", "KL", render_demo_svg(demo_rows, "kl")),
            ("layer41", "layer-41 rel L2", render_demo_svg(demo_rows, "layer41")),
        ],
    )
    disclosures = resolve_disclosures(data, arms, layers, latency)
    time_svg, time_note, boots_table = render_time_split(data, layers)
    st = data["ckks"]["single_token_8x_h100"]
    composite = "composite_fhe_accuracy"
    p3 = _arm(arms, "halo_p3")
    paired = data["eval"]["paired"]["halo_p3_vs_base_p3"]["metrics"][composite]
    attention = [r["layer"] for r in layers if r["type"] == "attention"]
    counts = Counter(r["type"] for r in layers)
    sec_main, sec_old = data["sec_main"], data["sec_old"]
    dnum = re.search(r"dnum (\d+)", data["ckks"]["chain"])
    if dnum is None:
        raise ValueError(f"halo_native_ckks_summary.json chain names no dnum: {data['ckks']['chain']!r}")
    pin = {p["label"]: p["value"] for p in pins}
    halo, base = data["eval"]["halo_native"], data["eval"]["reference"]["base"]
    lat = {r["key"]: r for r in latency}
    hidden = data["pilot"]["blocks"][0]["dims"]["hidden_size"]
    slots = data["run42"]["backend"]["slots"]
    block = 1 << (hidden - 1).bit_length()  # the hidden vector's slot block: the next power of two
    bundle = {
        "sources": sources,
        "pins": pins,
        "arms": arms,
        "latency": latency,
        "layers": layers,
        "demo": demo_rows,
        "disclosures": disclosures,
    }
    fields = {
        # Front matter
        "MODEL_ID": _esc(halo["repo"]),
        "BASE_ID": _esc(base["id"]),
        "BASE_REV": base["revision"],
        "HALO_BRANCH": _esc(halo["branch"]),
        "CIRCUITS_COMMIT": _short(halo["circuits_commit"]),
        "WEIGHTS_COMMIT": _short(halo["weights_commit"]),
        "DATASET": f"{_esc(data['manifest']['hf']['repo_id'])} @ {_short(data['manifest']['hf']['revision_sha'])}",
        "HALO_BASE_COMMIT": pin["Halo base_commit"],
        "ABSTRACT": render_abstract(data, arms, len(layers)) + " " + _esc(render_scope(data, demo_rows)),
        "SCOPE": _esc(render_scope(data, demo_rows)),
        "TEASER": render_teaser(data, arms, demo_rows),
        # Background and model
        "BOOT_MS_SHORT": f"{st['bootstrap_ms_mean']:.1f}",
        "BASE_STOCK": _pm(_arm(arms, "base_stock")["mean"][composite], _arm(arms, "base_stock")["std"][composite]),
        **{
            f"BASE_{c.upper()}": _pm(_arm(arms, f"base_{c}")["mean"][composite], _arm(arms, f"base_{c}")["std"][composite])
            for c in CIRCUIT_NAMES
        },
        "BASE_WINDOWS": "{} to {}".format(
            min(_arm(arms, "base_p3")["nonfinite_windows"].values()),
            max(_arm(arms, "base_p3")["nonfinite_windows"].values()),
        ),
        "N_MAMBA": str(counts["mamba"]),
        "N_MLP": str(counts["mlp"]),
        "N_ATTN": str(counts["attention"]),
        "ATTN_LAYERS": _listed([str(i) for i in attention]),
        "HIDDEN": f"{hidden:,}",
        "BLOCK_SLOTS": f"{block:,}",
        "SLOTS": f"{slots:,}",
        "LOG_N": str(int(data["run42"]["backend"]["log_n"])),
        "LANES": str(slots // block),
        "CANDIDATES_TABLE": render_candidates_table(data, layers, hidden),
        # Method
        **{f"LEVELS_{c.upper()}": str(_arm(arms, f"halo_{c}")["levels"]) for c in CIRCUIT_NAMES},
        **{f"REFRESH_{c.upper()}": str(_arm(arms, f"halo_{c}")["refreshes"]) for c in CIRCUIT_NAMES},
        "P3_SHA": _short(data["ckks"]["model"]["circuit_sha256"]),
        "HEONGPU_COMMIT": _short(pin["HEonGPU commit"]),
        "CHEDDAR_COMMIT": _short(pin["Cheddar commit"]),
        "ESTIMATOR_COMMIT": _short(sec_main["results"][0]["estimator_commit"]),
        "SEC_MAIN_BITS": f"{_security_bits(sec_main):.1f}",
        "SEC_MAIN_LOGPQ": f"{sec_main['log_pq']:.1f}",
        "SEC_OLD_BITS": f"{_security_bits(sec_old):.1f}",
        "SEC_OLD_LOGPQ": f"{sec_old['log_pq']:.1f}",
        "SEC_H": str(sec_main["dense_hamming_weight"]),
        "SEC_DNUM": dnum.group(1),
        "CORPUS_TABLE": render_corpus_table(data),
        # Results
        "PARETO_TABS": pareto_tabs,
        "PARETO_PANES": pareto_panes,
        "P3_COMPOSITE": _pm(p3["mean"][composite], p3["std"][composite]),
        "P3_VS_BASE": f"{_signed(paired['mean_delta'])} ± {paired['std_delta']:.1f}",
        "CIRCUIT_COST": render_circuit_cost(arms),
        "PPL_TEXT": render_ppl_text(data["eval"], arms),
        "ACCURACY_TABLE": render_accuracy_table(data["eval"], arms, len(layers)),
        **{
            f"HALO_{c.upper()}": _fmt(_arm(arms, f"halo_{c}")["mean"][composite]) for c in CIRCUIT_NAMES
        },
        "LAT_PILOT": f"{lat['day1']['s']:.1f}",
        "LAT_1X": f"{lat['l3_1x']['s']:.1f}",
        "LAT_8X_ONLINE": f"{lat['halo_8x']['online_s']:.2f}",
        "LAT_8X": f"{lat['halo_8x']['s']:.2f}",
        "DEMO_STEPS": str(len(demo_rows)),
        "DEMO_PREFILL": str(sum(r["phase"] == "prefill" for r in demo_rows)),
        "DEMO_GEN": str(sum(r["phase"] != "prefill" for r in demo_rows)),
        **resolve_stock_ops_fields(data["eval"]),
        "LATENCY_SVG": render_latency_svg(latency),
        "LATENCY_TABLE": render_latency_table(latency),
        "LATENCY_TEXT": render_latency_text(data, latency),
        "LATENCY_RECEIPTS": render_latency_receipts(latency),
        "N_LAYERS": str(len(layers)),
        "GPUS": str(st["gpus"]),
        "LAST_LAYER": str(layers[-1]["layer"]),
        "BATCH_USERS": str(next(r for r in latency if r["key"] == "b8_8x")["users"]),
        "SINGLE_TOKEN_TABLE": render_single_token_table(data, layers),
        "LAYER_SVG": render_layer_svg(layers, tolerance),
        "LAYER_TABLE": render_layer_table(layers),
        "LAYER_FACTS": _esc(
            f"{st['layers_passed']} of {len(layers)} layers pass the per-block rule (max abs or rel L2 below "
            f"{_sci(tolerance)}, dashed)."
        ),
        "LAYER_TEXT": render_layer_text(data, layers),
        "NEXT_TOKEN": render_next_token(data),
        "TIME_SPLIT_SVG": time_svg,
        "TIME_SPLIT_NOTE": time_note,
        "BOOTS_TABLE": boots_table,
        "DEMO_INTRO": render_demo_intro(data, demo_rows),
        "DEMO_TRANSCRIPT": render_demo_transcript(data, demo_rows),
        "DEMO_TABS": demo_tabs,
        "DEMO_PANES": demo_panes,
        "DEMO_TABLE": render_demo_table(data, demo_rows),
        "DEMO_TEXT": render_demo_text(data),
        # What comes next
        "BOOT_TEXT": render_boot_text(data, layers),
        "GAP_TEXT": render_gap_text(data["gap"]),
        "GAP_TABLE": render_gap_table(data["gap"]),
        "NORMFREE_TABLE": render_normfree_table(data["normfree"]),
        "BOOT_MS": f"{st['bootstrap_ms_mean']:.2f}",
        "BOOT_SHARE": f"{st['bootstrap_device_s'] / st['warm_s_per_token']:.0%}",
        "BOOTS": str(st["bootstraps"]),
        "BOOT_S": f"{st['bootstrap_device_s']:.2f}",
        "P3_GAP": f"{_arm(arms, 'halo_stock')['mean'][composite] - p3['mean'][composite]:.1f}",
        # Limitations, reproducibility, platforms
        "DISCLOSURES": "".join(f"<li>{_esc(c)}</li>" for c in disclosures),
        "SECURITY_TABLE": render_security_table(data),
        "PINS_TABLE": render_pins_table(data, pins),
        "SOURCES": "".join(
            f'<li><code>{_esc(s["path"])}</code> sha256 {s["sha256"][:12]}</li>' for s in sources
        ),
        "HF_SPEND": render_hf_spend(PACKAGE_DIR),
        "MODAL_SPEND": render_modal_spend(data, PACKAGE_DIR),
        "NEBIUS_SPEND": render_nebius_spend(data["nebius"]),
        "DATA_JSON": json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
    }
    page = template
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", value)
    leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", page)
    if leftover:
        raise ValueError(f"template placeholders without a value: {sorted(set(leftover))}")
    return page, bundle


def extract_article(page: str) -> str:
    """The paper alone: the <article class="journal-paper"> element with its scoped style and script."""
    body = page.rpartition("</head>")[2]
    match = re.search(r'<article class="journal-paper".*?</article>', body, re.S)
    if match is None:
        raise ValueError('the page has no <article class="journal-paper"> element')
    return match.group(0) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# Prose numbers and the receipts they cite

CITED_NUMBER = re.compile(r"(?<![\w.\-/@#^])\d(?:[\d,]*\d)?(?:\.\d+)?(?:e[-−]?\d+)?(?!\w)")
UNCHECKED_TAGS = {"style", "script", "code", "pre", "a"}
VOID_TAGS = {"br", "hr", "img", "input", "link", "meta", "source", "wbr", "col"}


class _CitedText(HTMLParser):
    """Each text run of the template with the ``data-src`` of its nearest cited ancestor (None when uncited)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.open: list[tuple[str, str | None]] = []
        self.runs: list[tuple[str | None, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in VOID_TAGS:
            self.open.append((tag, dict(attrs).get("data-src")))

    def handle_endtag(self, tag: str) -> None:
        while self.open and self.open.pop()[0] != tag:
            pass

    def handle_data(self, text: str) -> None:
        if any(tag in UNCHECKED_TAGS for tag, _ in self.open):
            return
        self.runs.append((next((src for _, src in reversed(self.open) if src is not None), None), text))


def check_cited_numbers(template: str, package_dir: Path) -> None:
    """Fail unless every number written into the template's prose appears in the results files its element cites.

    Numbers the builder fills in (placeholders) come from the loaded receipts and are not checked here. ``data-src``
    lists files relative to the package (``agent-docs/models/...`` relative to the repository); ``data-src="-"`` marks text whose numbers are not measurements (section and
    figure labels, dates, citations). Code, commands and links are skipped.
    """
    parser = _CitedText()
    parser.feed(template)
    texts: dict[str, str] = {}
    problems = []
    for src, text in parser.runs:
        numbers = CITED_NUMBER.findall(re.sub(r"\{\{[A-Z0-9_]+\}\}", " ", text))
        if not numbers or src == "-":
            continue
        snippet = " ".join(text.split())[:70]
        if src is None:
            problems.append(f"{numbers} cite no receipt: {snippet!r}")
            continue
        for rel in src.split():
            if rel not in texts:
                # Model docs live at the repository root; everything else is relative to the package.
                path = (package_dir.parents[1] if rel.startswith(MODEL_DOCS_DIR + "/") else package_dir) / rel
                if not path.is_file():
                    raise FileNotFoundError(f"data-src {rel} is missing under {path.parent}")
                texts[rel] = _read(path).decode("utf-8", "replace")
        cited = "".join(texts[rel] for rel in src.split())
        missing = [
            n for n in numbers if not any(form in cited for form in (n, n.replace(",", ""), n.replace("−", "-")))
        ]
        if missing:
            problems.append(f"{missing} not found in {src}: {snippet!r}")
    if problems:
        raise ValueError("prose numbers without a receipt:\n  " + "\n  ".join(problems))


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=here / "index.html")
    parser.add_argument("--template", type=Path, default=here / "template.html")
    parser.add_argument("--fragment", type=Path, default=None, help="also write the <article> alone, for a blog post")
    parser.add_argument("--export-json", type=Path, default=None, help="also write the page's data bundle as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", force=True)
    template = args.template.read_text(encoding="utf-8")
    check_cited_numbers(template, PACKAGE_DIR)
    data, sources = load_receipts(PACKAGE_DIR)
    page, bundle = build_page(template, data, resolve_source_pins(REPO_DIR), sources)
    args.out.write_text(page, encoding="utf-8")
    logger.info("Wrote %s (%d bytes) from %d receipts", args.out, len(page.encode()), len(sources))
    if args.fragment:
        fragment = extract_article(page)
        args.fragment.write_text(fragment, encoding="utf-8")
        logger.info("Wrote %s (%d bytes)", args.fragment, len(fragment.encode()))
    if args.export_json:
        args.export_json.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
        logger.info("Wrote %s", args.export_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
