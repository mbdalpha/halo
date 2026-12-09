"""Quality measurements for the FHE gate: WikiText-103 perplexity on a fixed token slice, and greedy accuracy on the
pre-registered ``arithmetic_algebra`` items graded by ``build_prereg_eval.grade_item``."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from competition.fhe_nemotron.build_prereg_eval import grade_item

FRESH_EVAL = Path(__file__).resolve().parent / "eval_data_prereg" / "fresh_eval_v1.jsonl"
WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1")


def wikitext_windows(tokenizer, split: str, max_tokens: int, seq_len: int, *, skip_tokens: int = 0) -> torch.Tensor:
    """``[N, seq_len]`` token windows: BOS, then ``seq_len - 1`` consecutive tokens of the split's joined text,
    taken from token ``skip_tokens`` until ``max_tokens`` text tokens are covered (a partial last window is dropped)."""
    rows = load_dataset(*WIKITEXT, split=split)["text"]
    body = seq_len - 1
    need = skip_tokens + max_tokens
    ids: list[int] = []
    # Tokenize in blocks so the train split never builds one giant string.
    for start in range(0, len(rows), 2000):
        ids.extend(tokenizer("".join(rows[start : start + 2000]), add_special_tokens=False)["input_ids"])
        if len(ids) >= need:
            break
    ids = ids[skip_tokens:need]
    n = len(ids) // body
    if n == 0:
        raise ValueError(f"{split} holds fewer than {body} tokens past token {skip_tokens}")
    text = torch.tensor(ids[: n * body], dtype=torch.long).view(n, body)
    bos = torch.full((n, 1), tokenizer.bos_token_id, dtype=torch.long)
    return torch.cat([bos, text], dim=1)


@torch.no_grad()
def perplexity(model, windows: torch.Tensor, *, batch_size: int = 1) -> dict:
    """Mean next-token NLL over every predicted position of ``windows`` and its exp; counts non-finite logits rows."""
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    nonfinite_rows = 0
    start = time.time()
    for i in range(0, windows.size(0), batch_size):
        batch = windows[i : i + batch_size].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1].float()
        finite = torch.isfinite(logits).all(dim=-1)
        nonfinite_rows += int((~finite).sum())
        logits = torch.where(finite[..., None], logits, torch.zeros_like(logits))
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1), reduction="none")
        nll = torch.where(finite.reshape(-1), nll, torch.full_like(nll, math.log(logits.size(-1))))
        total_nll += float(nll.sum())
        total_tokens += nll.numel()
    mean = total_nll / total_tokens
    return {
        "nll": mean,
        "ppl": math.exp(min(mean, 700.0)),
        "tokens": total_tokens,
        "nonfinite_rows": nonfinite_rows,
        "wall_s": round(time.time() - start, 1),
    }


def load_arithmetic_items(path: Path = FRESH_EVAL) -> list[dict]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [item for item in items if item["category"] == "arithmetic_algebra"]


def chat_prompt_ids(tokenizer, item: dict) -> list[int]:
    messages = [{"role": "system", "content": item["system_prompt"]}, {"role": "user", "content": item["prompt"]}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False
    )


@torch.no_grad()
def greedy_generate(model, tokenizer, prompts: list[list[int]], *, max_new_tokens: int, use_cache: bool) -> list[str]:
    """Left-padded batch greedy decoding. ``use_cache=False`` reruns the whole prefix each step, so the polynomial
    student decodes through the same parallel path its perplexity is measured on."""
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    width = max(len(p) for p in prompts)
    input_ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    attention_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    if use_cache:
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad,
        )
        new = out[:, width:]
    else:
        eos_ids = torch.tensor(sorted(eos), device=device)
        done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        steps = []
        # A finished row keeps decoding: everything after its EOS is cut below, so its tail never matters.
        for _ in range(max_new_tokens):
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -1]
            nxt = logits.argmax(dim=-1)
            steps.append(nxt)
            done |= torch.isin(nxt, eos_ids)
            input_ids = torch.cat([input_ids, nxt[:, None]], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(nxt)[:, None]], dim=1)
            if bool(done.all()):
                break
        new = torch.stack(steps, dim=1)
    texts = []
    for row in new.tolist():
        cut = next((i for i, t in enumerate(row) if t in eos), len(row))
        texts.append(tokenizer.decode(row[:cut], skip_special_tokens=True))
    return texts


def arithmetic_accuracy(
    model, tokenizer, items: list[dict], *, max_new_tokens: int, batch_size: int, use_cache: bool
) -> dict:
    start = time.time()
    records = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        texts = greedy_generate(
            model, tokenizer, [chat_prompt_ids(tokenizer, it) for it in chunk], max_new_tokens=max_new_tokens,
            use_cache=use_cache,
        )
        for item, text in zip(chunk, texts):
            graded = grade_item(item, text)
            records.append({"id": item["id"], "passed": bool(graded["passed"]), "extracted": graded.get("extracted"),
                            "response_tail": text[-300:]})
    correct = sum(r["passed"] for r in records)
    return {
        "accuracy": correct / len(records),
        "correct": correct,
        "n": len(records),
        "max_new_tokens": max_new_tokens,
        "wall_s": round(time.time() - start, 1),
        "records": records,
    }
