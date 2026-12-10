"""Cached decoding (model.generate, the path eval_fhe.py scores) against uncached decoding (the whole prefix every step,
the parallel path perplexity runs) of a checkpoint, greedy, on the first GSM8K test prompts: with stock ops, then under
a circuit at alpha 1. Bf16 noise alone can split the two paths on a near-tie, so the stock row is the reference.

    python cache_check.py <checkpoint> <circuit.json> <prompts> <new_tokens>
"""

import json
import os
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.eval_fhe import _prompt_ids
from competition.fhe_nemotron.gate_eval import greedy_generate, gsm8k_prompt
from competition.fhe_nemotron.patch_student import install_fhe_circuit
from competition.fhe_nemotron.schema import FHECircuitConfig


def compare(model, tokenizer, prompts: list[list[int]], new_tokens: int) -> dict:
    with torch.inference_mode():
        cached = greedy_generate(model, tokenizer, prompts, max_new_tokens=new_tokens, use_cache=True)
        full = greedy_generate(model, tokenizer, prompts, max_new_tokens=new_tokens, use_cache=False)
    shared = [len(os.path.commonprefix([a, b])) / max(len(a), len(b), 1) for a, b in zip(cached, full)]
    return {
        "rows_identical": sum(a == b for a, b in zip(cached, full)),
        "rows": len(prompts),
        "mean_shared_prefix_frac": round(sum(shared) / len(shared), 4),
        "first_pair": [cached[0][:300], full[0][:300]],
    }


def main() -> None:
    ckpt, circuit, n, new_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    rows = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    prompts = [_prompt_ids(tokenizer, [{"role": "user", "content": gsm8k_prompt(r["question"])}]) for r in rows]
    out = {"checkpoint": ckpt, "circuit": circuit, "new_tokens": new_tokens,
           "stock": compare(model, tokenizer, prompts, new_tokens)}
    ctrl = install_fhe_circuit(model, FHECircuitConfig.load(circuit))
    ctrl.set_alpha(1.0)
    model.eval()
    out["circuit_alpha1"] = compare(model, tokenizer, prompts, new_tokens)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
