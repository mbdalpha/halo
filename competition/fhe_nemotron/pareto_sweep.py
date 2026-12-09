"""Accuracy versus CKKS cost: the base model and ours under every preset's circuit, plus both with stock ops.

Each model loads once per sweep; per seed it scores the stock ops, then each preset's circuit. Every cell is an
eval_fhe report in ``--reports-dir`` and is skipped when already there, so a stopped sweep resumes. The join,
``pareto_frontier.json``, is what writeup/build_dashboard.py reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.fhe_nemotron.eval_fhe import (  # noqa: E402
    BASE_CIRCUIT_DIR,
    ScoreSettings,
    build_suite,
    load_model,
    resolve_circuit,
    resolve_revision,
    score_suite,
    score_under_circuit,
    write_report,
)
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, PRESETS  # noqa: E402

logger = logging.getLogger(__name__)

FRONTIER_SCHEMA_VERSION = 1
HEADLINE_METRIC = "composite_fhe_accuracy"


def cell_path(reports_dir: Path, role: str, seed: int, preset: str | None) -> Path:
    return reports_dir / f"{role}_seed{seed}_{preset or 'plaintext'}.json"


def resolve_circuits(model_id: str, presets: list[str], circuit_dir: Path | None) -> dict[str, Path]:
    """Every preset's circuit for ``model_id``, resolved before any model loads so a missing one fails first."""
    revision = resolve_revision(model_id, None)
    return {
        preset: resolve_circuit(
            model_id, revision, preset, circuit_dir / f"fhe_circuit_config_{preset}.json" if circuit_dir else None
        )
        for preset in presets
    }


def run_cells(
    role: str,
    model_id: str,
    circuits: dict[str, Path],
    seeds: list[int],
    reports_dir: Path,
    settings: ScoreSettings,
    limit: int | None,
) -> None:
    """Score every missing (seed, plaintext or preset) cell of one model, loading it once."""
    pending = [
        (seed, preset)
        for seed in seeds
        for preset in [None, *circuits]
        if not cell_path(reports_dir, role, seed, preset).is_file()
    ]
    if not pending:
        return
    revision = resolve_revision(model_id, None)
    model, tokenizer = load_model(model_id, revision)
    for seed in sorted({seed for seed, _ in pending}):
        torch.manual_seed(seed)
        tasks = build_suite(tokenizer, seed, limit=limit, ppl_window=settings.ppl_window)
        for preset in [p for s, p in pending if s == seed]:
            start = time.perf_counter()
            plain, fhe, circuit = None, None, None
            if preset is None:
                plain, records = score_suite(model, tokenizer, tasks, settings)
            else:
                fhe, records, circuit = score_under_circuit(model, tokenizer, tasks, settings, circuits[preset])
            write_report(
                cell_path(reports_dir, role, seed, preset),
                model_id=model_id,
                revision=revision,
                seed=seed,
                tasks=tasks,
                settings=settings,
                limit=limit,
                plain=plain,
                fhe=fhe,
                circuit=circuit,
                records=[{"mode": "fhe" if preset else "plaintext", **r} for r in records],
                timing={"wall_s": round(time.perf_counter() - start, 1)},
            )


def _mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    """Mean and sample std over seeds; both None when any seed has no value (a diverged perplexity stays visible)."""
    if not values or any(v is None for v in values):
        return None, None
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else None


def _summarize(dicts: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = sorted({k for d in dicts for k in d})
    pairs = {k: _mean_std([d.get(k) for d in dicts]) for k in keys}
    return {k: m for k, (m, _) in pairs.items()}, {k: s for k, (_, s) in pairs.items()}


def _mark_pareto_optimal(points: list[dict[str, Any]]) -> None:
    """A point is optimal when no other point costs no more refreshes and scores at least as high, one strictly."""
    for p in points:
        score, cost = p["metrics"].get(HEADLINE_METRIC), p["refreshes_per_token"]
        p["pareto_optimal"] = score is not None and not any(
            q is not p
            and q["metrics"].get(HEADLINE_METRIC) is not None
            and q["refreshes_per_token"] <= cost
            and q["metrics"][HEADLINE_METRIC] >= score
            and (q["refreshes_per_token"] < cost or q["metrics"][HEADLINE_METRIC] > score)
            for q in points
        )


def build_frontier(reports_dir: Path, models: dict[str, str], seeds: list[int], presets: list[str]) -> dict[str, Any]:
    """Join the cell reports into pareto_frontier.json: seed means and stds per (model, preset) with the circuit's
    CKKS levels and refreshes per token, plus each model's stock-op scores."""
    frontier: dict[str, Any] = {
        "schema_version": FRONTIER_SCHEMA_VERSION,
        "base_model": models["base"],
        "ours_model": models.get("ours"),
        "seeds": seeds,
        "presets": presets,
        "headline_metric": HEADLINE_METRIC,
        "points": [],
        "reports": {},
    }
    for role, model_id in models.items():
        cells = {}
        for preset in [None, *presets]:
            for seed in seeds:
                path = cell_path(reports_dir, role, seed, preset)
                report = json.loads(path.read_text(encoding="utf-8"))
                if report["model"] != model_id or report["seed"] != seed or report["preset"] != preset:
                    raise ValueError(
                        f"{path} holds model {report['model']} seed {report['seed']} preset "
                        f"{report['preset']}, expected {model_id} seed {seed} preset {preset}"
                    )
                cells[preset, seed] = report
                frontier["reports"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        mean, std = _summarize([cells[None, s]["plaintext_check"] for s in seeds])
        frontier[f"plaintext_{role}"], frontier[f"plaintext_{role}_stds"] = mean, std
        for preset in presets:
            circuits = {cells[preset, s]["fhe_config_sha256"] for s in seeds}
            if len(circuits) != 1:
                raise ValueError(f"{role} {preset} cells ran different circuits: {sorted(circuits)}")
            circuit = cells[preset, seeds[0]]["circuit"]
            metrics, stds = _summarize([cells[preset, s]["metrics"] for s in seeds])
            telemetry, _ = _summarize([cells[preset, s]["ckks_telemetry"] or {} for s in seeds])
            frontier["points"].append(
                {
                    "series": f"{role}_fhe",
                    "model": model_id,
                    "preset": preset,
                    "total_ckks_levels": circuit["total_ckks_levels"],
                    "refreshes_per_token": circuit["estimated_refreshes_per_token"],
                    "levels_by_block_type": circuit["levels_by_block_type"],
                    "circuit_sha256": circuit["file_sha256"],
                    "metrics": metrics,
                    "stds": stds,
                    "ckks_telemetry": telemetry,
                    "n_seeds": len(seeds),
                }
            )
    _mark_pareto_optimal(frontier["points"])
    return frontier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--ours-model", default=None, help="trained checkpoint; omitted, only the base series runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS), default=list(PRESETS))
    parser.add_argument(
        "--base-circuit-dir",
        type=Path,
        default=BASE_CIRCUIT_DIR,
        help="holds fhe_circuit_config_<preset>.json for the base model",
    )
    parser.add_argument(
        "--ours-circuit-dir", type=Path, default=None, help="default: the circuits shipped with --ours-model"
    )
    parser.add_argument("--reports-dir", type=Path, default=Path(tempfile.gettempdir(), "fhe_nemotron_pareto"))
    parser.add_argument("--out", type=Path, default=None, help="default: <reports-dir>/pareto_frontier.json")
    parser.add_argument("--limit", type=int, default=None, help="cap items per task for a smoke run")
    parser.add_argument("--batch-size", type=int, default=ScoreSettings.batch_size)
    parser.add_argument("--join-only", action="store_true", help="only join the reports already in --reports-dir")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)

    models = {"base": args.base_model, **({"ours": args.ours_model} if args.ours_model else {})}
    circuit_dirs = {"base": args.base_circuit_dir, "ours": args.ours_circuit_dir}
    if not args.join_only:
        circuits = {role: resolve_circuits(m, args.presets, circuit_dirs[role]) for role, m in models.items()}
        settings = ScoreSettings(batch_size=args.batch_size)
        for role, model_id in models.items():
            run_cells(role, model_id, circuits[role], args.seeds, args.reports_dir, settings, args.limit)
    frontier = build_frontier(args.reports_dir, models, args.seeds, args.presets)
    out = args.out or args.reports_dir / "pareto_frontier.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frontier, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s with %d points", out, len(frontier["points"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
