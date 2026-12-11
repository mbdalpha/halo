"""Check a halo_fhe_distill.py checkpoint: stock ``NemotronHForCausalLM`` weights that load with no missing or unexpected
key, finite logits with stock ops and under the saved ``fhe_circuit_config.json``, and weights that moved off the base.

    python competition/fhe_nemotron/results/halo_native/scripts/verify_checkpoint.py <checkpoint> [--out verify.json]
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.patch_student import install_fhe_circuit
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION, FHECircuitConfig

PROMPT = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--out")
    args = parser.parse_args()
    ckpt = Path(args.checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    ids = torch.tensor([tokenizer.apply_chat_template(PROMPT, tokenize=True, enable_thinking=False,
                                                      return_dict=False)], device="cuda")
    model, info = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                       output_loading_info=True)
    model = model.to("cuda").eval()
    base = AutoModelForCausalLM.from_pretrained(DEFAULT_BASE_MODEL, revision=DEFAULT_BASE_REVISION,
                                                dtype=torch.bfloat16).state_dict()
    trained = model.state_dict()
    moved = max(float((trained[k].float().cpu() - base[k].float()).abs().max()) for k in base)
    with torch.no_grad():
        stock = model(input_ids=ids, use_cache=False).logits.float()
        ctrl = install_fhe_circuit(model, FHECircuitConfig.load(ckpt / "fhe_circuit_config.json"))
        ctrl.set_alpha(1.0)
        circuit = model(input_ids=ids, use_cache=False).logits.float()
    report = {
        "checkpoint": str(ckpt),
        "class": type(model).__name__,
        "missing_keys": sorted(info["missing_keys"]),
        "unexpected_keys": sorted(info["unexpected_keys"]),
        "same_keys_as_base": set(trained) == set(base),
        "max_abs_weight_change": moved,
        "stock_logits_finite": bool(torch.isfinite(stock).all()),
        "circuit_logits_finite": bool(torch.isfinite(circuit).all()),
        "stock_vs_circuit_top1_agree": float((stock.argmax(-1) == circuit.argmax(-1)).float().mean()),
        "circuit": ctrl.config.summary.to_dict(),
    }
    print(json.dumps(report), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    ok = (report["class"] == "NemotronHForCausalLM" and not report["missing_keys"] and not report["unexpected_keys"]
          and report["same_keys_as_base"] and report["stock_logits_finite"] and report["circuit_logits_finite"]
          and moved > 0)
    if not ok:
        raise SystemExit(f"checkpoint check failed: {report}")


if __name__ == "__main__":
    main()
