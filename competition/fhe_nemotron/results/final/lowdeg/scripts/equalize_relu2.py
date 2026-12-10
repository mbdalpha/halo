"""Per-neuron power-of-two equalization of every ReLU^2 MLP: up_proj row j times 2^-e_j and down_proj column j times
2^2e_j, with 2^e_j the smallest power of two >= neuron j's largest |input| on the corpus calib rows (stock ops), floored
at 2^-floor_log2 of the layer's largest. ReLU^2 is homogeneous of degree 2 and power-of-two scaling is exact in bf16,
so the stock model computes bit-identical logits (checked here), while each ReLU^2 site's inputs shrink to within a
factor of two of [-1, 1] per neuron: one polynomial domain then fits every neuron, not the few that carry the outliers.

    python equalize_relu2.py --model <repo or dir> [--revision <rev>] --corpus <repo@rev> --out <checkpoint dir>
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.patch_student import get_nemotron_backbone
from competition.fhe_nemotron.seq_calibrate import calibration_rows


def neuron_absmax(model, ids: torch.Tensor, mask: torch.Tensor, prefix: int) -> dict[int, torch.Tensor]:
    """Per MLP layer: each neuron's largest |up_proj output| over the rows' real positions past the plaintext prefix."""
    backbone, _ = get_nemotron_backbone(model)
    keep = mask.bool().clone()
    keep[:, :prefix] = False
    out: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(backbone.layers):
        mixer = layer.mixer
        if hasattr(mixer, "up_proj") and hasattr(mixer, "down_proj"):
            def hook(_m, _args, y, i=i):
                out[i] = y.detach()[keep].abs().amax(0).float()
            handles.append(mixer.up_proj.register_forward_hook(hook))
    with torch.no_grad():
        model.base_model(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in handles:
        h.remove()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default="")
    p.add_argument("--corpus", required=True)
    p.add_argument("--calib-rows", type=int, default=128)
    p.add_argument("--prefix", type=int, default=5)
    p.add_argument("--floor-log2", type=int, default=6, help="no neuron scales by more than 2^this below its layer's max")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rev = args.revision or None
    tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=rev, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    ids, mask = calibration_rows(tok, corpus=args.corpus, corpus_rows=args.calib_rows)
    check_ids = ids[:4]
    with torch.no_grad():
        before = model(input_ids=check_ids, attention_mask=mask[:4], use_cache=False).logits
    amax = neuron_absmax(model, ids, mask, args.prefix)
    backbone, _ = get_nemotron_backbone(model)
    stats = {}
    for i, m in amax.items():
        e = torch.ceil(torch.log2(m.clamp_min(1e-30)))
        e = torch.maximum(e, e.max() - args.floor_log2)
        mixer = backbone.layers[i].mixer
        with torch.no_grad():
            up = torch.exp2(-e).to(mixer.up_proj.weight.dtype)
            mixer.up_proj.weight.mul_(up[:, None])
            if mixer.up_proj.bias is not None:
                mixer.up_proj.bias.mul_(up)
            mixer.down_proj.weight.mul_(torch.exp2(2 * e).to(mixer.down_proj.weight.dtype)[None, :])
        stats[str(i)] = {"neurons": int(m.numel()), "abs_max": float(m.max()), "e_min": int(e.min()), "e_max": int(e.max()),
                         "floored": int((torch.ceil(torch.log2(m.clamp_min(1e-30))) < e).sum()),
                         "neuron_max_q50_q90_q99": [float(v) for v in m.quantile(torch.tensor([0.5, 0.9, 0.99], device=m.device))]}
        print(json.dumps({"layer": i, **stats[str(i)]}), flush=True)
    with torch.no_grad():
        after = model(input_ids=check_ids, attention_mask=mask[:4], use_cache=False).logits
    diff = float((after.float() - before.float()).abs().max())
    print(json.dumps({"stock_logits_max_abs_diff": diff}), flush=True)
    if diff != 0.0:
        raise SystemExit(f"equalization changed the stock logits by {diff}")
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    (args.out / "equalization.json").write_text(json.dumps({"source": args.model, "revision": args.revision,
                                                            "corpus": args.corpus, "floor_log2": args.floor_log2,
                                                            "stock_logits_max_abs_diff": diff, "layers": stats}, indent=1))


if __name__ == "__main__":
    main()
