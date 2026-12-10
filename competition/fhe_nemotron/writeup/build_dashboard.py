#!/usr/bin/env python3
"""Build the standalone results dashboard (writeup/index.html) from the measured receipts in results/.

Every number on the page is read from a JSON receipt at build time; a missing receipt or field fails the build.
The page is one self-contained HTML file: server-rendered SVG charts, inline CSS and JS, no network requests.

    python3 competition/fhe_nemotron/writeup/build_dashboard.py [--out PATH] [--export-json PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PACKAGE_DIR.parents[1]

RECEIPTS = {
    "summary": "results/final/eval_3seed_summary.json",
    "frontier": "results/final/pareto_frontier.json",
    "heongpu": "results/ckks/gpu_summary_final.json",
    "cheddar": "results/ckks/gpu_summary_cheddar.json",
    "run42": "results/ckks/receipt_final-p2-42layer-gpu.json",
    "exact42": "results/ckks/receipt_final-p2-42layer-plaintext.json",
    "manifest": "results/data/corpus_manifest.json",
    "dedup": "results/data/dedup_report.json",
    "nebius": "results/data/nebius_receipt.json",
}
MODAL_LEDGER = "results/gate/modal_ledger.jsonl"
# (label, file relative to the repo root, assignment whose quoted value is the pin)
SOURCE_PINS = [
    ("Halo base_commit", "competition/submission.yaml", "base_commit"),
    ("HEonGPU commit", "competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py", "HEONGPU_COMMIT"),
    ("Cheddar commit", "competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py", "CHEDDAR_COMMIT"),
]

METRICS = {
    "composite_fhe_accuracy": ("Composite", "%", True),
    "gsm8k_acc": ("GSM8K", "%", True),
    "arc_challenge_acc": ("ARC-Challenge", "%", True),
    "ifeval_strict_acc": ("IFEval strict", "%", True),
    "fresh_prereg_acc": ("fresh_eval_v1", "%", True),
    "wikitext103_ppl": ("WikiText-103 ppl", "", False),
}
# Display names for verifier config keys; an unknown key renders as itself.
CONFIG_NAMES = {
    "p1c_channel_major": "P1c, channel-major Mamba packing",
    "p1c_state_major": "P1c, state-major Mamba packing",
    "p1c_tier12": "P1c, slim boot + pre-compensation",
    "p2_tier12": "P2 circuit, pilot weights",
    "final_p2": "P2, submitted weights",
    "final_p2n0": "P2 without Newton steps",
    "cheddar_p2_h192": "Cheddar port, P2, h=192 secret",
    "cheddar_p2_dense": "Cheddar port, P2, dense secret",
}
PRESET_NAMES = {"p15": "P1.5", "p2n0": "P2n0"}
SERIES_CLASS = {"trained": "s1", "base": "s2", "base_selfcal": "s3"}
SERIES_NAME = {"trained": "Trained", "base": "Base", "base_selfcal": "Base, self-calibrated control"}
LIBRARY_CLASS = {"HEonGPU": "s1", "Cheddar": "s3"}


# ---------------------------------------------------------------------------------------------------------------
# Loading


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_receipts(package_dir: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Read every receipt the page needs; raises FileNotFoundError naming the first one missing."""
    data, sources = {}, []
    for key, rel in RECEIPTS.items():
        path = package_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"receipt {rel} is missing under {package_dir}; rerun the job that writes it")
        data[key] = json.loads(path.read_text(encoding="utf-8"))
        sources.append({"path": f"competition/fhe_nemotron/{rel}", "sha256": _sha256(path)})
    ledger_path = package_dir / MODAL_LEDGER
    data["ledger"] = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line]
    sources.append({"path": f"competition/fhe_nemotron/{MODAL_LEDGER}", "sha256": _sha256(ledger_path)})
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


def _sci(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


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


# ---------------------------------------------------------------------------------------------------------------
# Chart 1: 3-seed accuracy against CKKS depth


def _series_of(point: dict[str, Any]) -> str:
    if point["series"] == "ours_fhe":
        return "trained"
    return "base_selfcal" if point["preset"].endswith("self") else "base"


def resolve_stock_refs(frontier: dict[str, Any], summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Stock-op reference rows: frontier means, with stds from the frontier or else the 3-seed summary arms."""
    refs = []
    for role, series, arm in (("base", "base", "base_stock"), ("ours", "trained", "trained_stock")):
        means = frontier.get(f"plaintext_{role}")
        if not means:
            continue
        arm_row = (summary or {}).get("arms", {}).get(arm, {})
        stds = frontier.get(f"plaintext_{role}_stds") or arm_row.get("std") or {}
        label = arm_row.get("label") or f"{SERIES_NAME[series]}, stock ops"
        refs.append({"series": series, "label": label, "metrics": means, "stds": stds, "seeds": arm_row.get("seeds")})
    return refs


def render_pareto_svg(
    frontier: dict[str, Any], summary: dict[str, Any] | None = None, metric: str = "composite_fhe_accuracy"
) -> str:
    """One metric's accuracy-vs-CKKS-levels chart: circuit points with ±std bars, stock ops as reference bands."""
    width, height, left, right, top, bottom = 760, 430, 58, 210, 24, 52
    points = [p for p in frontier["points"] if p["metrics"].get(metric) is not None]
    skipped = [p.get("label") or f"{p['series']} {p['preset']}" for p in frontier["points"] if p not in points]
    refs = [r for r in resolve_stock_refs(frontier, summary) if r["metrics"].get(metric) is not None]
    label, unit, _ = METRICS[metric]

    def spread(row: dict[str, Any]) -> tuple[float, float]:
        mean, std = row["metrics"][metric], (row.get("stds") or {}).get(metric) or 0.0
        return mean - std, mean + std

    if not points:
        return f'<p class="note">No circuit has a finite {_esc(label)} value.</p>'
    ys = [v for row in points + refs for v in spread(row)]
    yticks = _nice_ticks(min(ys), max(ys))
    xs = [p["total_ckks_levels"] for p in points]
    xticks = _nice_ticks(min(xs) - 30, max(xs) + 30)
    x = Scale((xticks[0], xticks[-1]), (left, width - right))
    y = Scale((yticks[0], yticks[-1]), (height - bottom, top))
    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="{_esc(label)} against CKKS levels per token">'
    ]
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
    for ref in refs:
        mean, std = ref["metrics"][metric], (ref["stds"] or {}).get(metric)
        cls = SERIES_CLASS[ref["series"]]
        tip = _tip(ref["label"], f"{label}: {_pm(mean, std, 2)}", "stock ops: not CKKS-evaluable")
        out.append(f'<g class="mark" tabindex="0" data-tip="{tip}"><title>{tip}</title>')
        if std:
            out.append(
                f'<rect class="band {cls}" x="{left}" width="{width - right - left}" '
                f'y="{y(mean + std):.1f}" height="{y(mean - std) - y(mean + std):.1f}"/>'
            )
        out.append(
            f'<line class="ref {cls}" x1="{left}" x2="{width - right}" y1="{y(mean):.1f}" y2="{y(mean):.1f}"/>'
            f'<text class="direct" x="{width - right + 8}" y="{y(mean) + 4:.1f}">{SERIES_NAME[ref["series"]]}, stock ops</text></g>'
        )
    dodge = {"trained": 0, "base": -7, "base_selfcal": 7}
    for p in points:
        series = _series_of(p)
        cls = SERIES_CLASS[series]
        mean, std = p["metrics"][metric], (p.get("stds") or {}).get(metric)
        n_seeds = p.get("n_seeds") or len(p.get("seeds") or [])
        cx, cy = x(p["total_ckks_levels"]) + dodge[series], y(mean)
        name = p.get("label") or f"{SERIES_NAME[series]}, {p['preset']}"
        tip = _tip(
            name,
            f"{label}: {_pm(mean, std, 2)}  (n={n_seeds} seed{'s' if n_seeds != 1 else ''})",
            f"{p['total_ckks_levels']} levels, {p['refreshes_per_token']} ref/tok",
        )
        out.append(f'<g class="mark" tabindex="0" data-tip="{tip}"><title>{tip}</title>')
        if std:
            y0, y1 = y(mean - std), y(mean + std)
            out.append(
                f'<line class="err {cls}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y0:.1f}" y2="{y1:.1f}"/>'
                f'<line class="err {cls}" x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y0:.1f}" y2="{y0:.1f}"/>'
                f'<line class="err {cls}" x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y1:.1f}" y2="{y1:.1f}"/>'
            )
        hollow = " hollow" if n_seeds == 1 else ""
        out.append(f'<circle class="dot {cls}{hollow}" cx="{cx:.1f}" cy="{cy:.1f}" r="5"/>')
        if series == "trained":
            out.append(
                f'<text class="direct" x="{cx + 8:.1f}" y="{cy - 8:.1f}">{_esc(PRESET_NAMES.get(p["preset"], p["preset"].upper()))}'
                f"{' (n=1)' if n_seeds == 1 else ''}</text>"
            )
        out.append("</g>")
    out.append("</svg>")
    if skipped:
        out.append(f'<p class="note">Not plotted, undefined on this metric: {_esc("; ".join(skipped))}.</p>')
    return "".join(out)


def render_pareto_table(frontier: dict[str, Any], summary: dict[str, Any] | None = None) -> str:
    head = "".join(f'<th class="num">{_esc(METRICS[m][0])}</th>' for m in METRICS)
    rows = []
    for ref in resolve_stock_refs(frontier, summary):
        cells = "".join(f'<td class="num">{_pm(ref["metrics"].get(m), ref["stds"].get(m), 2)}</td>' for m in METRICS)
        seeds = ",".join(map(str, ref["seeds"] or [])) or "-"
        rows.append(
            f'<tr><td>{_esc(ref["label"])}</td><td>{seeds}</td><td class="num">-</td><td class="num">-</td>{cells}</tr>'
        )
    for p in frontier["points"]:
        stds = p.get("stds") or {}
        cells = "".join(f'<td class="num">{_pm(p["metrics"].get(m), stds.get(m), 2)}</td>' for m in METRICS)
        seeds = ",".join(map(str, p.get("seeds") or [])) or str(p.get("n_seeds", ""))
        name = p.get("label") or f"{SERIES_NAME[_series_of(p)]}, {p['preset']}"
        rows.append(
            f'<tr><td>{_esc(name)}</td><td>{seeds}</td><td class="num">{p["total_ckks_levels"]}</td>'
            f'<td class="num">{p["refreshes_per_token"]}</td>{cells}</tr>'
        )
    return (
        '<table><thead><tr><th>Model / circuit</th><th>Seeds</th><th class="num">CKKS levels</th>'
        f'<th class="num">Ref/tok</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


# ---------------------------------------------------------------------------------------------------------------
# Chart 2: H100 latency progression


def resolve_latency_rows(
    heongpu: dict[str, Any], cheddar: dict[str, Any], run42: dict[str, Any]
) -> list[dict[str, Any]]:
    """s/token including the amortized Mamba state refresh, per verifier config, plus the measured 42-layer run."""
    rows = []
    for p in heongpu["progression"]:
        rows.append(
            {
                "key": p["label"],
                "library": "HEonGPU",
                "kind": "sum of measured per-layer latencies",
                "s": p["online_s_per_token_incl_state_refresh"],
                "online_s": p["online_s_per_token"],
                "bootstraps": p["bootstraps_per_token_incl_state_refresh"],
                "commit": p["commit"],
            }
        )
    stack = run42["stack"]
    config = next(c for c in heongpu["configs"].values() if c["coefficients"] == stack["coefficients"]["path"])
    tokens_per_refresh = config["mamba_state_refresh"]["tokens_per_refresh"]
    rows.append(
        {
            "key": "measured_42_layer",
            "library": "HEonGPU",
            "kind": "measured 42-layer encrypted run, on-GPU bf16 weights, just-in-time diagonals",
            "s": stack["online_total_s"] + stack["state_refresh"]["total_s"] / tokens_per_refresh,
            "online_s": stack["online_total_s"],
            "bootstraps": stack["bootstraps"] + stack["state_refresh"]["bootstraps"] / tokens_per_refresh,
            "commit": run42["model"]["revision"][:8],
        }
    )
    for p in cheddar["progression"]:
        if p["label"] == cheddar["baseline"]:
            continue
        rows.append(
            {
                "key": p["label"],
                "library": "Cheddar",
                "kind": "sum of measured per-layer latencies",
                "s": p["online_s_per_token_incl_state_refresh"],
                "online_s": p["online_s_per_token"],
                "bootstraps": p["bootstraps_per_token_incl_state_refresh"],
                "commit": p.get("commit") or "-",
            }
        )
    baseline = rows[0]["s"]
    for row in rows:
        row["name"] = (
            "Measured 42-layer run (P2, submitted)"
            if row["key"] == "measured_42_layer"
            else CONFIG_NAMES.get(row["key"], row["key"])
        )
        row["speedup"] = baseline / row["s"]
    return rows


def render_latency_svg(rows: list[dict[str, Any]]) -> str:
    width, row_h, left, right, top = 760, 36, 250, 190, 12
    height = top + row_h * len(rows) + 40
    xticks = _nice_ticks(0, max(r["s"] for r in rows))
    x = Scale((0, xticks[-1]), (left, width - right))
    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Seconds per token by verifier '
        'configuration"><defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><line class="hatch" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>'
    ]
    axis_y = top + row_h * len(rows)
    for t in xticks:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{axis_y}"/>')
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{axis_y + 16}" text-anchor="middle">{t:g}</text>')
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 4}" text-anchor="middle">'
        "seconds per token, one H100, Mamba state refresh amortized</text>"
    )
    best = max(rows, key=lambda r: r["speedup"])
    for i, r in enumerate(rows):
        y0 = top + i * row_h + 6
        bar_h = row_h - 12
        cls = LIBRARY_CLASS[r["library"]]
        measured = r["key"] == "measured_42_layer"
        tip = _tip(
            r["name"],
            f"{r['library']}, {r['kind']}",
            f"{r['s']:.1f} s/token with state refresh, {r['online_s']:.1f} s online",
            f"{r['bootstraps']:.0f} bootstraps/token, {r['speedup']:.2f}x vs first row, commit {r['commit']}",
        )
        out.append(f'<g class="mark" tabindex="0" data-tip="{tip}"><title>{tip}</title>')
        out.append(
            f'<text class="label" x="{left - 10}" y="{y0 + bar_h / 2 + 4:.1f}" text-anchor="end">{_esc(r["name"])}</text>'
        )
        out.append(
            f'<rect class="bar {cls}" x="{left}" y="{y0}" width="{x(r["s"]) - left:.1f}" height="{bar_h}" rx="3"/>'
        )
        if measured:
            out.append(
                f'<rect fill="url(#hatch)" x="{left}" y="{y0}" width="{x(r["s"]) - left:.1f}" height="{bar_h}" rx="3"/>'
            )
        strong = ' class="value strong"' if r is best else ' class="value"'
        out.append(
            f'<text{strong} x="{x(r["s"]) + 8:.1f}" y="{y0 + bar_h / 2 + 4:.1f}">{r["s"]:.1f} s · '
            f"{r['bootstraps']:.0f} boots · {r['speedup']:.2f}×</text></g>"
        )
    out.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{axis_y}"/></svg>')
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------
# Chart 3: per-layer error of the 42-layer encrypted run


def resolve_layer_rows(run42: dict[str, Any], exact42: dict[str, Any]) -> list[dict[str, Any]]:
    exact = {layer["layer_index"]: layer["errors_vs_pytorch_student"] for layer in exact42["stack"]["layers"]}
    rows = []
    for layer in run42["stack"]["layers"]:
        err = layer["errors_vs_pytorch_student"]
        rows.append(
            {
                "layer": layer["layer_index"],
                "type": layer["block_type"],
                "rel_l2": err["relative_l2_error"],
                "max_abs": err["max_abs_error"],
                "ref_max_abs": err["ref_max_abs"],
                "exact_rel_l2": exact[layer["layer_index"]]["relative_l2_error"],
                "exact_max_abs": exact[layer["layer_index"]]["max_abs_error"],
                "passed": layer["passed"],
                "latency_s": layer["latency_s"]["online"],
                "bootstraps": layer["gpu"]["online"]["ops"]["bootstraps"],
            }
        )
    return rows


def render_trajectory_svg(rows: list[dict[str, Any]], metric: str, tolerance: float) -> str:
    width, height, left, right, top, bottom = 760, 380, 64, 24, 20, 74
    exact_key = f"exact_{metric}"
    values = [r[k] for r in rows for k in (metric, exact_key)] + [tolerance]
    lo, hi = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
    x = Scale((0, len(rows) - 1), (left + 8, width - right - 8))
    y = Scale((10.0**lo, 10.0**hi), (height - bottom, top), log=True)
    name = "relative L2 error" if metric == "rel_l2" else "max abs error"
    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Per-layer {name}, layers 0 to {len(rows) - 1}">'
    ]
    for e in range(lo, hi + 1):
        out.append(
            f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(10.0**e):.1f}" y2="{y(10.0**e):.1f}"/>'
        )
        out.append(f'<text class="tick" x="{left - 8}" y="{y(10.0**e) + 4:.1f}" text-anchor="end">1e{e}</text>')
    ty = y(tolerance)
    out.append(f'<line class="tol" x1="{left}" x2="{width - right}" y1="{ty:.1f}" y2="{ty:.1f}"/>')
    out.append(f'<text class="direct" x="{left + 6}" y="{ty - 6:.1f}">per-block gate {_sci(tolerance)}</text>')
    for key, cls in ((exact_key, "s2"), (metric, "s1")):
        path = " ".join(f"{'M' if i == 0 else 'L'}{x(r['layer']):.1f},{y(r[key]):.1f}" for i, r in enumerate(rows))
        out.append(f'<path class="line {cls}" d="{path}"/>')
    glyph = {"mamba": "M", "mlp": "–", "attention": "A"}
    for r in rows:
        cx = x(r["layer"])
        tip = _tip(
            f"layer {r['layer']} ({r['type']}): {'passes' if r['passed'] else 'misses'} the per-block gate",
            f"H100 {name}: {_sci(r[metric])}",
            f"exact-arithmetic stand-in: {_sci(r[exact_key])}",
            f"output max abs {r['ref_max_abs']:.3g}; {r['latency_s']:.2f} s, {r['bootstraps']} bootstraps",
        )
        out.append(f'<g class="mark" tabindex="0" data-tip="{tip}"><title>{tip}</title>')
        out.append(f'<rect class="hit" x="{cx - 7:.1f}" y="{top}" width="14" height="{height - bottom - top}"/>')
        out.append(f'<circle class="dot s2 small" cx="{cx:.1f}" cy="{y(r[exact_key]):.1f}" r="2.5"/>')
        out.append(f'<circle class="dot s1" cx="{cx:.1f}" cy="{y(r[metric]):.1f}" r="4"/>')
        if not r["passed"]:
            out.append(f'<circle class="fail" cx="{cx:.1f}" cy="{y(r[metric]):.1f}" r="7.5"/>')
        out.append(
            f'<text class="glyph" x="{cx:.1f}" y="{height - bottom + 16}" text-anchor="middle">{glyph.get(r["type"], "?")}</text>'
        )
        if r["layer"] % 5 == 0:
            out.append(
                f'<text class="tick" x="{cx:.1f}" y="{height - bottom + 32}" text-anchor="middle">{r["layer"]}</text>'
            )
        out.append("</g>")
    out.append(
        f'<text class="axis-label" x="{(left + width - right) / 2}" y="{height - 14}" text-anchor="middle">'
        "layer (M Mamba-2, – ReLU² MLP, A attention)</text>"
    )
    out.append(
        f'<text class="axis-label" transform="translate(16 {(top + height - bottom) / 2}) rotate(-90)" '
        f'text-anchor="middle">{name} vs PyTorch</text></svg>'
    )
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------
# Page sections


def _tile(label: str, value: str, detail: str, status: str = "") -> str:
    badge = f'<span class="badge {status}">{"pass" if status == "good" else "miss"}</span>' if status else ""
    return f'<div class="tile"><div class="tile-label">{_esc(label)}{badge}</div><div class="tile-value">{_esc(value)}</div><div class="tile-detail">{_esc(detail)}</div></div>'


def resolve_peak_gib(run42: dict[str, Any]) -> float:
    memory = run42["stack"]["run"]["memory"]
    return memory["pool_peak_in_use_gib"] + memory["weights_device_gib"] + memory["jit_scratch_gib"]


def render_kpis(data: dict[str, Any], latency: list[dict[str, Any]]) -> str:
    arms = data["summary"]["arms"]
    trained, base = arms["trained_p2"], arms["base_p2"]
    metric = "composite_fhe_accuracy"
    check = data["summary"]["halo_check_4"]
    graded = {m: v for m, v in check.items() if v.get("passes_3pt") is not None}
    misses = [
        f"{METRICS[m][0]} {v['mean_delta']:+.1f} ± {v['std_delta']:.1f}"
        for m, v in graded.items()
        if not v["passes_3pt"]
    ]
    measured = next(r for r in latency if r["key"] == "measured_42_layer")
    fastest = min(latency, key=lambda r: r["s"])
    nt = data["run42"]["stack"]["next_token"]
    dedup = data["dedup"]
    tiles = [
        _tile(
            "Composite under the submitted P2 circuit",
            f"{_pm(trained['mean'][metric], trained['std'][metric])}",
            f"Base under the same circuit: {_pm(base['mean'][metric], base['std'][metric])} "
            f"({trained['mean'][metric] - base['mean'][metric]:+.1f} pts, seeds {','.join(map(str, trained['seeds']))})",
        ),
        _tile(
            "Halo check #4: stock ops within 3 pts of base",
            f"{len(graded) - len(misses)} of {len(graded)} benchmarks",
            "Misses: " + "; ".join(misses) if misses else "All graded benchmarks pass",
            "bad" if misses else "good",
        ),
        _tile(
            "All 42 layers encrypted, one H100",
            f"{measured['s']:.1f} s/token",
            f"{measured['online_s']:.1f} s online + amortized state refresh; peak {resolve_peak_gib(data['run42']):.1f} GiB in use",
        ),
        _tile(
            "Decrypted next token vs PyTorch",
            ("Top-5 identical" if nt["top5"]["same_order"] else f"Top-5 overlap {nt['top5']['overlap']}/5")
            + ("" if nt["top1"]["agree"] else ", top-1 differs"),
            f"top-1 {nt['top1']['decrypted_token']}; KL {_sci(nt['kl_pytorch_to_decrypted'])}, "
            f"logits rel L2 {_sci(nt['logits_errors']['relative_l2_error'])}",
        ),
        _tile(
            "Fastest configuration",
            f"{fastest['s']:.1f} s/token",
            f"{fastest['name']}: {fastest['speedup']:.2f}× the first H100 circuit (sum of per-layer latencies)",
        ),
        _tile(
            "Distillation corpus",
            f"{data['manifest']['total_rows']:,} rows",
            f"{dedup['final_overlaps_total']} exact / 13-gram / Jaccard overlaps with the eval sets after decontamination",
        ),
    ]
    return "".join(tiles)


def render_next_token(run42: dict[str, Any]) -> str:
    nt = run42["stack"]["next_token"]
    toks = "".join(f"<code>{_esc(repr(t)[1:-1])}</code>" for t in nt["top5"]["decrypted_tokens"])
    agrees = nt["decrypted_top1_agrees_with"]
    disagree = [k.replace("_", " ") for k, v in agrees.items() if not v]
    lines = [
        f"<li>Decrypted top-5, in order: {toks}</li>",
        f"<li>PyTorch chain reference top-5: {'identical, same order' if nt['top5']['same_order'] else 'different'}"
        f" ({nt['top5']['overlap']}/5 overlap); top-1 margin {nt['top1_logit_margin_pytorch']:.2f} logits</li>",
        f"<li>KL(PyTorch ‖ decrypted) = {_sci(nt['kl_pytorch_to_decrypted'])}; logits max abs error "
        f"{_sci(nt['logits_errors']['max_abs_error'])} on a max logit of {nt['logits_errors']['ref_max_abs']:.1f}</li>",
    ]
    if disagree:
        lines.append(
            f"<li>Top-1 differs from the {', '.join(disagree)} reference: that forward keeps attention exact, while the "
            "encrypted circuit and its PyTorch chain run decode attention as polynomials.</li>"
        )
    return f'<ul class="facts">{"".join(lines)}</ul>'


def render_layer_table(rows: list[dict[str, Any]]) -> str:
    body = "".join(
        f'<tr><td class="num">{r["layer"]}</td><td>{r["type"]}</td><td class="num">{_sci(r["rel_l2"])}</td>'
        f'<td class="num">{_sci(r["exact_rel_l2"])}</td><td class="num">{_sci(r["max_abs"])}</td>'
        f'<td class="num">{r["ref_max_abs"]:.3g}</td><td class="num">{r["latency_s"]:.2f}</td>'
        f'<td class="num">{r["bootstraps"]}</td><td>{"yes" if r["passed"] else "no"}</td></tr>'
        for r in rows
    )
    return (
        '<table><thead><tr><th class="num">Layer</th><th>Type</th><th class="num">rel L2 (H100)</th>'
        '<th class="num">rel L2 (exact)</th><th class="num">max abs</th><th class="num">output max abs</th>'
        '<th class="num">s</th><th class="num">boots</th><th>gate</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def render_latency_table(rows: list[dict[str, Any]]) -> str:
    body = "".join(
        f"<tr><td>{_esc(r['name'])}</td><td>{r['library']}</td><td>{_esc(r['kind'])}</td>"
        f'<td class="num">{r["online_s"]:.1f}</td><td class="num">{r["s"]:.1f}</td>'
        f'<td class="num">{r["bootstraps"]:.0f}</td><td class="num">{r["speedup"]:.2f}×</td><td><code>{_esc(r["commit"])}</code></td></tr>'
        for r in rows
    )
    return (
        '<table><thead><tr><th>Configuration</th><th>Library</th><th>Source</th><th class="num">online s</th>'
        '<th class="num">+ state refresh s</th><th class="num">boots/token</th><th class="num">speedup</th><th>commit</th>'
        f"</tr></thead><tbody>{body}</tbody></table>"
    )


def _kv_table(rows: list[tuple[str, str]]) -> str:
    return (
        '<table class="kv"><tbody>'
        + "".join(f"<tr><th>{_esc(k)}</th><td>{v}</td></tr>" for k, v in rows)
        + "</tbody></table>"
    )


def render_provenance(data: dict[str, Any], pins: list[dict[str, str]]) -> str:
    manifest, dedup, nebius, summary, run42 = (
        data["manifest"],
        data["dedup"],
        data["nebius"],
        data["summary"],
        data["run42"],
    )
    pass1 = dedup["pass1_remove"]["counts"]
    removed_by = ", ".join(f"{v} {k}" for k, v in dedup["pass1_remove"]["contamination_by_eval_source"].items())
    reaudit = dedup["final_reaudit"]
    benchmarks = ", ".join(f"{k} ({v['item_count']:,})" for k, v in dedup["benchmarks"].items())
    corpus = _kv_table(
        [
            (
                "Rows",
                f"{manifest['total_rows']:,} ({', '.join(f'{k} {v["rows"]:,}' for k, v in manifest['splits'].items())})",
            ),
            ("Sources", ", ".join(f"{k} {v:,}" for k, v in manifest["rows_by_source_group"].items())),
            ("Audited against", benchmarks),
            ("Removed before release", f"{pass1['removed_contaminated']} rows by 13-gram match ({removed_by})"),
            (
                "Final re-audit",
                "; ".join(
                    f"{split}: {r['exact_overlaps']} exact, {r['ngram13_overlaps']} 13-gram, {r['jaccard_overlaps']} Jaccard"
                    for split, r in reaudit.items()
                )
                + f"; train/calib row-hash overlap {dedup['train_calib_row_hash_overlap']}",
            ),
        ]
    )
    model_pins = [
        ("Base model", f"<code>{_esc(summary['base_model']['id'])}@{summary['base_model']['revision']}</code>"),
        (
            "Trained model",
            f"<code>{_esc(summary['trained_model']['id'])}@{summary['trained_model']['revision']}</code>",
        ),
        ("Distillation dataset", f"<code>{_esc(manifest['hf']['repo_id'])}@{manifest['hf']['revision_sha']}</code>"),
        ("Encrypted run circuit (sha256)", f"<code>{run42['stack']['coefficients']['sha256']}</code>"),
        (
            "fresh_eval_v1 (normalized sha256)",
            f"<code>{dedup['benchmarks']['fresh_eval_v1']['normalized_sha256']}</code>",
        ),
    ] + [(p["label"], f'<code>{p["value"]}</code> <span class="muted">({_esc(p["source"])})</span>') for p in pins]
    ledger = data["ledger"]
    modal_usd = sum(row.get("est_cost_usd") or 0.0 for row in ledger)
    spend = _kv_table(
        [
            (
                nebius["provider"],
                f"${nebius['totals']['estimated_usd']:.2f} of a ${nebius['cap_usd']:.0f} cap; "
                f"{nebius['totals']['requests']:,} requests, {nebius['totals']['completion_tokens']:,} completion tokens "
                f"({_esc(nebius['pricing_basis'])})",
            ),
            (
                "Modal, training and eval jobs",
                f"${modal_usd:.2f} over {len(ledger)} ledger entries (list price from client wall time, an upper bound). "
                "CKKS verifier runs are billed separately and itemized in the writeup.",
            ),
        ]
    )
    return (
        f'<div class="grid2"><div><h3>Corpus and decontamination</h3>{corpus}</div>'
        f"<div><h3>Pins</h3>{_kv_table(model_pins)}<h3>Spend receipts</h3>{spend}</div></div>"
    )


def resolve_caveats(data: dict[str, Any], latency: list[dict[str, Any]], layers: list[dict[str, Any]]) -> list[str]:
    summary, run42, cheddar = data["summary"], data["run42"], data["cheddar"]
    caveats = []
    for metric, row in summary["halo_check_4"].items():
        if row.get("passes_3pt") is False:
            caveats.append(
                f"Halo check #4 fails on {METRICS[metric][0]}: trained stock ops {row['mean_delta']:+.1f} ± "
                f"{row['std_delta']:.1f} pts vs base ({row['gained']} items gained, {row['lost']} lost, sign test "
                f"p = {row['sign_test_p']:.3f})."
            )
    single = [a["label"] for a in summary["arms"].values() if len(a["seeds"]) == 1]
    if single:
        caveats.append(f"Single-seed rows, no std: {'; '.join(single)}.")
    n_attention = sum(r["type"] == "attention" for r in layers)
    caveats.append(
        f"Evaluation decodes with {summary['decoding']}. The P2 circuit keeps the {n_attention} attention layers exact "
        "in these accuracy numbers; the encrypted run evaluates decode attention as polynomials refit on the decode row."
    )
    tol = run42["tolerance_max_abs"]
    missed = [r for r in layers if not r["passed"]]
    exact_missed = [r for r in missed if min(r["exact_rel_l2"], r["exact_max_abs"]) >= tol]
    caveats.append(
        f"The 42-layer run is one prompt ({run42['stack']['layers'][0]['input']['prompt_tokens']} tokens), "
        f"one decoded token. {len(layers) - len(missed)} of {len(layers)} layers pass the per-block {_sci(tol)} gate. "
        f"Layers {', '.join(str(r['layer']) for r in missed)} miss it; {len(exact_missed)} of those "
        f"{len(missed)} miss it in exact arithmetic too."
    )
    summed = [r["name"] for r in latency if r["kind"].startswith("sum")]
    caveats.append(
        f"Only the measured 42-layer row is one wall-clock run. The other {len(summed)} latency rows are sums of "
        "measured per-layer latencies (21 Mamba + 17 MLP + 4 attention) with pre-encoded diagonals, and the rows mix "
        "circuits and weights (P1c pilot to P2 submitted). State refresh is amortized over the tokens one refresh serves."
    )
    dense = cheddar["measured_stacks"].get("cheddar_p2_dense")
    if dense:
        over = [
            f"layer {layer['layer_index']} ({_sci(layer['max_abs_error'])} max abs)"
            for layer in dense["per_layer"]
            if layer["max_abs_error"] > tol
        ]
        caveats.append(
            "Cheddar's fast row uses a sparse h=192 secret, HEonGPU's setting, not Cheddar's own dense-secret 128-bit "
            "chain; neither chain was rerun through the lattice estimator."
            + (f" Under the dense secret the 4-layer stack exceeds the gate at {', '.join(over)}." if over else "")
        )
    return caveats


# ---------------------------------------------------------------------------------------------------------------
# Assembly


def build_page(
    template: str, data: dict[str, Any], pins: list[dict[str, str]], sources: list[dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    summary, frontier, run42 = data["summary"], data["frontier"], data["run42"]
    latency = resolve_latency_rows(data["heongpu"], data["cheddar"], run42)
    layers = resolve_layer_rows(run42, data["exact42"])
    tolerance = run42["tolerance_max_abs"]
    metric_tabs, metric_panes = [], []
    for i, (metric, (label, _, higher)) in enumerate(METRICS.items()):
        selected = "true" if i == 0 else "false"
        hint = "higher is better" if higher else "lower is better"
        metric_tabs.append(
            f'<button type="button" role="tab" aria-selected="{selected}" data-pane="pareto-{metric}">{_esc(label)}</button>'
        )
        metric_panes.append(
            f'<div class="pane" id="pareto-{metric}"{"" if i == 0 else " hidden"}><p class="note">{_esc(label)}, {hint}. '
            f"Mean ± sample std over seeds.</p>{render_pareto_svg(frontier, summary, metric)}</div>"
        )
    traj_tabs, traj_panes = [], []
    for i, (metric, label) in enumerate((("rel_l2", "relative L2"), ("max_abs", "max abs"))):
        traj_tabs.append(
            f'<button type="button" role="tab" aria-selected="{"true" if i == 0 else "false"}" data-pane="traj-{metric}">{label}</button>'
        )
        traj_panes.append(
            f'<div class="pane" id="traj-{metric}"{"" if i == 0 else " hidden"}>{render_trajectory_svg(layers, metric, tolerance)}</div>'
        )
    stack = run42["stack"]
    bundle = {
        "sources": sources,
        "pins": pins,
        "pareto": {"frontier": frontier, "stock": resolve_stock_refs(frontier, summary)},
        "latency": latency,
        "layers": layers,
        "next_token": stack["next_token"],
        "caveats": resolve_caveats(data, latency, layers),
    }
    fields = {
        "MODEL_ID": _esc(summary["trained_model"]["id"]),
        "BASE_ID": _esc(summary["base_model"]["id"]),
        "KPIS": render_kpis(data, latency),
        "PARETO_TABS": "".join(metric_tabs),
        "PARETO_PANES": "".join(metric_panes),
        "PARETO_TABLE": render_pareto_table(frontier, summary),
        "LATENCY_SVG": render_latency_svg(latency),
        "LATENCY_TABLE": render_latency_table(latency),
        "TRAJ_TABS": "".join(traj_tabs),
        "TRAJ_PANES": "".join(traj_panes),
        "LAYER_TABLE": render_layer_table(layers),
        "NEXT_TOKEN": render_next_token(run42),
        "RUN42_FACTS": _esc(
            f"{len(layers)} layers, {stack['bootstraps']} bootstraps and {stack['online_diagonal_encodes']:,} just-in-time "
            f"diagonal encodes per token, {stack['run']['weights']['matrices']} bf16 weight matrices "
            f"({stack['run']['weights']['device_gib']:.1f} GiB) resident on the GPU; {run42['backend']['library']} "
            f"{run42['backend']['preset']}, N = 2^{run42['backend']['log_n']:.0f}, {run42['backend']['gpu']}."
        ),
        "PROVENANCE": render_provenance(data, pins),
        "CAVEATS": "".join(f"<li>{_esc(c)}</li>" for c in bundle["caveats"]),
        "SOURCES": "".join(
            f'<li><code>{_esc(s["path"])}</code> <span class="muted">sha256 {s["sha256"][:12]}</span></li>'
            for s in sources
        ),
        "DATA_JSON": json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/"),
    }
    page = template
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", value)
    leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", page)
    if leftover:
        raise ValueError(f"template placeholders without a value: {sorted(set(leftover))}")
    return page, bundle


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=here / "index.html")
    parser.add_argument("--template", type=Path, default=here / "template.html")
    parser.add_argument("--export-json", type=Path, default=None, help="also write the page's data bundle as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", force=True)
    data, sources = load_receipts(PACKAGE_DIR)
    page, bundle = build_page(args.template.read_text(encoding="utf-8"), data, resolve_source_pins(REPO_DIR), sources)
    args.out.write_text(page, encoding="utf-8")
    logger.info("Wrote %s (%d bytes) from %d receipts", args.out, len(page.encode()), len(sources))
    if args.export_json:
        args.export_json.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
        logger.info("Wrote %s", args.export_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
