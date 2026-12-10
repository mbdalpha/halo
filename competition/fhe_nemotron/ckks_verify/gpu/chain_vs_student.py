"""Where the stack's PyTorch chain leaves the circuit student's own forward, per layer, at the last prompt token.

    modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::script \
        --path ckks_verify/gpu/chain_vs_student.py --args "--fhe-config /cfg/final-p3-fhe-circuit-config.json"

The encrypted stack is compared with a chain of single blocks computed as the fixtures compute them (export_ckks_blocks
._run_block: a Mamba block runs every token through its polynomial single-token step). The circuit student's own forward
(eval_fhe's) runs each Mamba block's chunked scan instead. For every layer i this prints, at the last token:

  block: rel L2 of _run_block(layer i, the student's input to i) against the student's input to i + 1, one block's
         semantic gap with no carried error;
  chain: rel L2 of the chained token's input to i + 1 (each block on the previous chained output) against the student's.

Then the next-token logits of both through the circuit's final norm and lm_head. First it prints, per static-decay
Mamba layer, how far the step's static_dA is from the scan's exp(-exp(A_log) static_dt); --consistent-dA makes them
equal before running.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from competition.fhe_nemotron.export_ckks_blocks import (  # noqa: E402
    DEFAULT_PROMPT,
    _chained,
    _mark_prefix,
    _run_block,
    load_stock_model,
)
from competition.fhe_nemotron.patch_student import get_nemotron_backbone, install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.schema import FHECircuitConfig  # noqa: E402


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="mbdalpha/nemotron-3-nano-4b-fhe")
    p.add_argument("--revision", default="028bf61efe95ac2543b7d01eaa7e7c9d4381da48")
    p.add_argument("--fhe-config", type=Path, required=True)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--consistent-dA", action="store_true",
                   help="replace each static decay's static_dA by exp(-exp(A_log) static_dt), the decay the scan uses")
    p.add_argument("--alpha", type=float, default=None, help="override the circuit's poly_alpha (0: every op exact)")
    p.add_argument("--prefix", type=int, default=None, help="override the circuit's plaintext prefix length")
    a = p.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    ids = tok(a.prompt, return_tensors="pt").input_ids
    model = load_stock_model(a.model, a.revision, tiny=False)
    cfg = FHECircuitConfig.load(a.fhe_config)
    if a.alpha is not None:
        cfg.poly_alpha = a.alpha
    if a.prefix is not None:
        cfg.plaintext_prefix_tokens = a.prefix
    install_fhe_circuit(model, cfg)
    print(json.dumps({"poly_alpha": cfg.poly_alpha, "plaintext_prefix_tokens": cfg.plaintext_prefix_tokens}), flush=True)
    model.eval()
    backbone, norm_attr = get_nemotron_backbone(model)
    layers, final_norm = backbone.layers, getattr(backbone, norm_attr)

    # A static decay's step multiplies the state by static_dA; its scan takes log dA = -exp(A_log) static_dt.
    mismatch = {}
    for i, layer in enumerate(layers):
        decay = getattr(layer.mixer, "decay", None)
        if decay is None or decay.mode != "static":
            continue
        scan_dA = torch.exp(-torch.exp(layer.mixer.A_log.float()) * decay.static_dt.float())
        mismatch[i] = float(((decay.static_dA.float() - scan_dA).abs() / scan_dA).max())
        if a.consistent_dA:
            decay._register_fp32_buffer("static_dA", scan_dA)
    print(json.dumps({"static_dA_vs_scan_max_rel": mismatch, "consistent_dA": a.consistent_dA}), flush=True)

    # The student's own forward: every layer's input, and the final norm's.
    seen: dict[int, torch.Tensor] = {}
    hooks = [layer.register_forward_pre_hook(
        lambda _m, args, kwargs, i=i: seen.__setitem__(i, (args[0] if args else kwargs["hidden_states"]).detach().float()),
        with_kwargs=True) for i, layer in enumerate(layers)]
    hooks.append(final_norm.register_forward_pre_hook(lambda _m, args: seen.__setitem__(len(layers), args[0].detach().float())))
    with torch.no_grad():
        student_logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
    for h in hooks:
        h.remove()

    rows, last = [], None
    for i, layer in enumerate(layers):
        kind = type(layer.mixer).__name__
        with torch.no_grad():
            single = _run_block(layer, seen[i])[:, -1:]
            last = _run_block(layer, _chained(seen[i], last))[:, -1:]
        target = seen[i + 1][:, -1:]
        rows.append({"layer": i, "mixer": kind, "block_rel_l2": _rel(single, target), "chain_rel_l2": _rel(last, target)})
        print(json.dumps(rows[-1]), flush=True)

    t = ids.shape[1] - 1
    _mark_prefix(final_norm, t, 1)
    with torch.no_grad():
        chain_logits = model.get_output_embeddings()(final_norm(last))[0, 0].float()
    top = lambda z: [(int(i), tok.decode([int(i)]), round(float(z[i]), 3)) for i in z.topk(5).indices]  # noqa: E731
    by_kind: dict[str, float] = {}
    for r in rows:
        by_kind[r["mixer"]] = max(by_kind.get(r["mixer"], 0.0), r["block_rel_l2"])
    print(json.dumps({"max_block_rel_l2_by_mixer": by_kind, "student_top5": top(student_logits),
                      "chain_top5": top(chain_logits),
                      "chain_vs_student_logits_rel_l2": _rel(chain_logits, student_logits)}, indent=1))


if __name__ == "__main__":
    main()
