"""Which of eval_fhe's seed-0 WikiText-103 windows a circuit leaves non-finite, and where each one first goes wrong.

    python nonfinite_windows.py --model <repo or dir> [--revision R] --fhe-config <circuit.json> --out <report.json>

Runs every window the judged eval scores (alpha 1, no clamp) with forward hooks on every leaf module and norm. Per
non-finite window: the first module whose output is non-finite and the norms whose input variance left their domain
the furthest (variance over v_max, or v_min over variance), so a soft norm overflowing past its domain is told apart
from a static norm's own output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from competition.fhe_nemotron.eval_fhe import ScoreSettings, load_model, load_wikitext_task
from competition.fhe_nemotron.patch_student import install_fhe_circuit, op_family
from competition.fhe_nemotron.poly_ops import PolyRMSNorm
from competition.fhe_nemotron.schema import FHECircuitConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--fhe-config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, tokenizer = load_model(args.model, args.revision or None)
    task = load_wikitext_task(tokenizer, 0, ScoreSettings().ppl_window, None)
    cfg = FHECircuitConfig.load(args.fhe_config)
    ctrl = install_fhe_circuit(model, cfg)
    model.eval()
    ctrl.set_alpha(1.0)
    prefix = cfg.plaintext_prefix_tokens
    sites = {id(m): site for site, mods in ctrl.norm_sites().items() for m in mods}
    first: list[str] = []
    excursion: dict[str, float] = {}

    def hook(name):
        def fn(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            if not first and isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
                first.append(f"{name} ({type(module).__name__}, {op_family(module)}, site {sites.get(id(module))})")
            if isinstance(module, PolyRMSNorm):
                x = inputs[0].float()
                if module.group_size is not None and len(inputs) > 1 and inputs[1] is not None:
                    x = x * module._apply_gate(inputs[1])
                    v = x.reshape(*x.shape[:-1], module.n_groups, module.group_size).square().mean(-1)
                else:
                    v = x.square().mean(-1, keepdim=True)
                v = v[:, prefix:] + module.variance_epsilon
                ratio = torch.maximum(v / module.v_max_buf, module.v_min_buf / v).max().item()
                key = f"{name} ({sites.get(id(module))}, deg {module.deg})"
                excursion[key] = max(excursion.get(key, 0.0), ratio)

        return fn

    for name, mod in model.named_modules():
        if (mod is not model and not list(mod.children())) or isinstance(mod, PolyRMSNorm):
            mod.register_forward_hook(hook(name))
    report = {"model": args.model, "revision": args.revision, "fhe_config": args.fhe_config,
              "windows": len(task.items), "nonfinite": []}
    with torch.no_grad():
        for item in task.items:
            first.clear()
            excursion.clear()
            ids = torch.tensor([item.target["ids"]], device="cuda")
            logits = model(input_ids=ids, use_cache=False).logits
            if not torch.isfinite(logits).all():
                worst = sorted(excursion.items(), key=lambda kv: -kv[1])[:6]
                report["nonfinite"].append({"id": item.id, "first_nonfinite": first[:1],
                                            "worst_norm_excursions_x_domain": [(k, round(v, 2)) for k, v in worst]})
                print(json.dumps(report["nonfinite"][-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"windows": report["windows"], "nonfinite": len(report["nonfinite"])}), flush=True)


if __name__ == "__main__":
    main()
