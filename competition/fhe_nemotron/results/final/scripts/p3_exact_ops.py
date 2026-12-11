"""Leave-one-exact ablation of the P3 circuit on one model load: each arm holds one op family exact.

Scores eval_fhe.py's seed-0 GSM8K and ARC-Challenge slices and WikiText-103 windows (the items of
results/final/eval/trained_s0_p3.json) with eval_fhe's own graders and settings, and writes ``<out>/<arm>.json`` plus
``<out>/<arm>.responses.jsonl`` as each arm finishes. An arm that would not finish inside ``--budget-min`` is skipped
and listed in ``<out>/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.fhe_nemotron.eval_fhe import (  # noqa: E402
    ARC_CHALLENGE,
    GSM8K,
    ScoreSettings,
    describe_circuit,
    load_hub_task,
    load_model,
    load_wikitext_task,
    score_task,
)
from competition.fhe_nemotron.patch_student import install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.schema import FHECircuitConfig  # noqa: E402

logger = logging.getLogger(__name__)

# Arm -> op families held exact under the circuit; None runs stock ops with no circuit installed. Run in this order,
# so a budget cut drops the stock re-check (already on file in trained_s0_p15.json) first.
ARMS: dict[str, tuple[str, ...] | None] = {
    "p3_all": (),
    "exact_mamba_decay": ("mamba_decay",),
    "exact_norm": ("norm",),
    "exact_mamba_norm": ("mamba_norm",),
    "exact_acts": ("mlp", "mamba_silu"),
    "exact_attn": ("attn",),
    "stock": None,
}


def score_arm(model, tokenizer, tasks, settings, controller) -> tuple[dict, list[dict]]:
    summaries, records, telemetry = {}, [], []
    for task in tasks:
        start = time.perf_counter()
        summary, task_records, task_telemetry = score_task(model, tokenizer, task, settings, controller)
        summaries[task.name] = {**summary, "wall_time_s": round(time.perf_counter() - start, 1)}
        records += task_records
        telemetry += task_telemetry
        logger.info("%s: %s", task.name, summaries[task.name])
    mean_telemetry = {k: sum(t[k] for t in telemetry) / len(telemetry) for k in telemetry[0]} if telemetry else None
    return {"tasks": summaries, "ckks_telemetry": mean_telemetry}, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mbdalpha/nemotron-3-nano-4b-fhe")
    parser.add_argument("--revision", default="028bf61efe95ac2543b7d01eaa7e7c9d4381da48")
    parser.add_argument(
        "--fhe-config", type=Path, default=Path(__file__).parents[1] / "p3" / "p3-fhe-circuit-config.json"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of " + ",".join(ARMS))
    parser.add_argument("--budget-min", type=float, default=32.0, help="skip an arm that would end past this")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    arms = args.arms.split(",")
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms {sorted(unknown)}")

    start = time.perf_counter()
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, args.revision or None)  # "" for a local checkpoint
    settings = ScoreSettings()
    tasks = [
        load_hub_task("gsm8k", GSM8K, args.seed, None),
        load_hub_task("arc_challenge", ARC_CHALLENGE, args.seed, None),
        load_wikitext_task(tokenizer, args.seed, settings.ppl_window, None),
    ]
    cfg = FHECircuitConfig.load(args.fhe_config)
    circuit = describe_circuit(args.fhe_config, cfg)
    device = next(model.parameters()).device
    controller = install_fhe_circuit(model, cfg)
    model.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "circuit": circuit,
        "suite": {t.name: t.provenance for t in tasks},
        "settings": {"batch_size": settings.batch_size, "max_new_tokens": settings.max_new_tokens},
        "env": {
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        },
        "load_s": round(time.perf_counter() - start, 1),
        "arms": {},
        "skipped": [],
    }
    longest_arm_s = 0.0
    for arm in arms:
        elapsed = time.perf_counter() - start
        if elapsed + 1.15 * longest_arm_s > 60 * args.budget_min:
            manifest["skipped"].append(arm)
            logger.info("skip %s: %.0fs elapsed, longest arm took %.0fs", arm, elapsed, longest_arm_s)
            continue
        exact_ops = ARMS[arm]
        if exact_ops is None and controller.is_active:
            controller.unwrap_fhe_circuit()
            model.to(device).eval()
        elif exact_ops is not None:
            controller.set_alpha(1.0, exact_ops=exact_ops)
        logger.info("== %s: exact %s", arm, exact_ops)
        t0 = time.perf_counter()
        body, records = score_arm(model, tokenizer, tasks, settings, controller if exact_ops is not None else None)
        wall = round(time.perf_counter() - t0, 1)
        longest_arm_s = max(longest_arm_s, wall)
        report = {"arm": arm, "exact_ops": None if exact_ops is None else sorted(exact_ops), "wall_s": wall, **body}
        (args.out / f"{arm}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.out / f"{arm}.responses.jsonl").write_text(
            "".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8"
        )
        manifest["arms"][arm] = {"exact_ops": report["exact_ops"], "wall_s": wall}
        manifest["wall_s"] = round(time.perf_counter() - start, 1)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("%s", json.dumps({k: v for k, v in manifest.items() if k in ("arms", "skipped", "wall_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
