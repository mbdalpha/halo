"""Score a judged circuit on the seed-0 items of p3_exact_ops.py and count where its Mamba decay polynomials go.

Same model load, tasks, graders and settings as p3_exact_ops.py (eval_fhe.py's GSM8K and ARC-Challenge slices and
WikiText-103 windows of results/final/eval/trained_s0_p3.json), one arm. Writes ``<out>/<arm>.json``,
``<out>/<arm>.responses.jsonl`` and ``<out>/manifest.json``. For a poly_selective circuit, ``<arm>.json`` also holds
``decay_telemetry``: per layer and per path (``prefill``, the parallel scan; ``decode``, the single-token recurrence),
over encrypted positions only (plaintext prefix and padding excluded), how often ``P_h(u)`` was negative, zero, above
1 or outside the scan's former clamp ``[1e-4, 0.99999]``, and how often ``u`` left its calibrated domain.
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
)
from competition.fhe_nemotron.patch_student import install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.poly_ops import PolyMamba2Decay  # noqa: E402
from competition.fhe_nemotron.results.final.scripts.p3_exact_ops import score_arm  # noqa: E402
from competition.fhe_nemotron.schema import FHECircuitConfig  # noqa: E402

logger = logging.getLogger(__name__)

COUNTS = ("positions", "nonfinite", "negative", "zero", "above_1", "outside_old_clamp", "u_out_of_domain")


def _finite_or_none(value: torch.Tensor) -> float | None:
    """A path with no encrypted position (or a NaN extreme) has no finite extreme."""
    out = float(value)
    return out if abs(out) != float("inf") and out == out else None


class DecayTelemetry:
    """Forward hooks on every poly_selective ``PolyMamba2Decay``; counts stay on the GPU until ``report``."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.acc: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        self.handles = [
            mod.register_forward_hook(self._hook(name))
            for name, mod in model.named_modules()
            if isinstance(mod, PolyMamba2Decay) and mod.mode == "poly_selective"
        ]

    def _hook(self, name: str):
        layer = name.split(".")[2]

        def hook(mod: PolyMamba2Decay, args: tuple, output: tuple) -> None:
            dt_raw, dt_bias = args[0], args[1]
            dA = output[1]
            u = dt_raw.float() + dt_bias.float()
            plain = mod._plain_rows(u)
            enc = torch.ones_like(u, dtype=torch.bool) if plain is None else ~plain.expand_as(u)
            t = (2.0 * u - (mod.u_max + mod.u_min)) / (mod.u_max - mod.u_min)
            flags = {
                "positions": enc,
                "nonfinite": enc & ~torch.isfinite(dA),
                "negative": enc & (dA < 0),
                "zero": enc & (dA == 0),
                "above_1": enc & (dA > 1),
                "outside_old_clamp": enc & ((dA < 1e-4) | (dA > 0.99999)),
                "u_out_of_domain": enc & (t.abs() > 1),
            }
            path = "decode" if u.shape[1] == 1 else "prefill"
            acc = self.acc.setdefault((layer, path), {})
            for key, mask in flags.items():
                acc[key] = acc.get(key, 0) + mask.sum()
            big = torch.tensor(float("-inf"), device=u.device)
            acc["dA_min"] = torch.minimum(acc.get("dA_min", -big), torch.where(enc, dA, -big).min())
            acc["dA_max"] = torch.maximum(acc.get("dA_max", big), torch.where(enc, dA, big).max())
            acc["max_abs_t"] = torch.maximum(acc.get("max_abs_t", big), torch.where(enc, t.abs(), big).max())

        return hook

    def report(self) -> dict:
        by_layer: dict[str, dict] = {}
        totals = {path: dict.fromkeys(COUNTS, 0) for path in ("prefill", "decode")}
        for (layer, path), acc in sorted(self.acc.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
            row = {k: int(acc[k]) for k in COUNTS}
            row.update({k: _finite_or_none(acc[k]) for k in ("dA_min", "dA_max", "max_abs_t")})
            by_layer.setdefault(layer, {})[path] = row
            for k in COUNTS:
                totals[path][k] += row[k]
            for k, pick in (("dA_min", min), ("dA_max", max), ("max_abs_t", max)):
                seen = [v for v in (totals[path].get(k), row[k]) if v is not None]
                totals[path][k] = pick(seen) if seen else None
        return {"totals": totals, "by_layer": by_layer}

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mbdalpha/nemotron-3-nano-4b-fhe")
    parser.add_argument("--revision", default="028bf61efe95ac2543b7d01eaa7e7c9d4381da48")
    parser.add_argument("--fhe-config", type=Path, required=True)
    parser.add_argument("--arm", default="p3_selective")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)

    start = time.perf_counter()
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, args.revision)
    settings = ScoreSettings()
    tasks = [
        load_hub_task("gsm8k", GSM8K, args.seed, None),
        load_hub_task("arc_challenge", ARC_CHALLENGE, args.seed, None),
        load_wikitext_task(tokenizer, args.seed, settings.ppl_window, None),
    ]
    cfg = FHECircuitConfig.load(args.fhe_config)
    device = next(model.parameters()).device
    controller = install_fhe_circuit(model, cfg)
    model.to(device).eval()
    controller.set_alpha(1.0, exact_ops=())
    telemetry = DecayTelemetry(model)
    load_s = round(time.perf_counter() - start, 1)

    t0 = time.perf_counter()
    body, records = score_arm(model, tokenizer, tasks, settings, controller)
    wall = round(time.perf_counter() - t0, 1)
    report = {"arm": args.arm, "exact_ops": [], "wall_s": wall, **body, "decay_telemetry": telemetry.report()}
    telemetry.remove()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.arm}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / f"{args.arm}.responses.jsonl").write_text(
        "".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8"
    )
    manifest = {
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "circuit": describe_circuit(args.fhe_config, cfg),
        "suite": {t.name: t.provenance for t in tasks},
        "settings": {"batch_size": settings.batch_size, "max_new_tokens": settings.max_new_tokens},
        "env": {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None, "torch": torch.__version__},
        "load_s": load_s,
        "arms": {args.arm: {"exact_ops": [], "wall_s": wall}},
        "wall_s": round(time.perf_counter() - start, 1),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("%s", json.dumps({"tasks": body["tasks"], "decay": report["decay_telemetry"]["totals"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
