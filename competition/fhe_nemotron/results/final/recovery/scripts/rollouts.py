"""The base model's own greedy answers to corpus prompts, as token-id rows for ``train_fhe_distill.py --rows-jsonl``.

    python rollouts.py --corpus repo@rev --out <dir> [--if-rows 2400] [--replay-rows 800]

A prompt is the first user turn of a corpus train row (with the system message before it, if any), taken in a
seeded order (``--seed``) and deduplicated by text: ``instruction_following`` rows for the IF share, and
``math_reasoning``, ``stem_reasoning`` and ``knowledge_chat`` rows for the replay share. Prompts sharing any
13-word shingle with an IFEval prompt (all 541) are dropped. Each prompt is rendered as eval_fhe renders an eval
prompt (chat template, reasoning off) and answered by greedy decoding on eval_fhe's left-padded batched path with stock
ops. A row is the prompt ids followed by the answer ids up to and including the first stop id, or ``--max-new-tokens``
of them (``truncated``). Rows are appended to ``<out>/base_rollouts.jsonl`` batch by batch; ``<out>/rollouts_manifest.json``
records counts, lengths, truncation and the IFEval overlap check.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import GenerationConfig

from competition.fhe_nemotron import eval_fhe as E
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION
from competition.fhe_nemotron.seq_calibrate import corpus_chats

IF_DOMAINS = ("instruction_following",)
REPLAY_DOMAINS = ("math_reasoning", "stem_reasoning", "knowledge_chat")
SHINGLE = 13


def shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def first_turn(messages: list[dict]) -> list[dict] | None:
    for i, m in enumerate(messages):
        if m["role"] == "user":
            head = [x for x in messages[:i] if x["role"] == "system"]
            return [*head, {"role": "user", "content": m["content"]}]
    return None


def pick_prompts(chats: list[dict], domains: tuple[str, ...], n: int, taken: set[str], ifeval: set,
                 tok, max_prompt_tokens: int) -> tuple[list[dict], dict[str, int]]:
    picked, dropped = [], {"duplicate": 0, "ifeval_overlap": 0, "too_long": 0, "no_user_turn": 0}
    for c in chats:
        if len(picked) == n:
            break
        if c["domain"] not in domains:
            continue
        msgs = first_turn(c["messages"])
        if msgs is None:
            dropped["no_user_turn"] += 1
            continue
        key = json.dumps(msgs, sort_keys=True)
        if key in taken:
            dropped["duplicate"] += 1
            continue
        if shingles(" ".join(m["content"] for m in msgs)) & ifeval:
            dropped["ifeval_overlap"] += 1
            continue
        ids = E._prompt_ids(tok, msgs)
        if len(ids) > max_prompt_tokens:
            dropped["too_long"] += 1
            continue
        taken.add(key)
        picked.append({"domain": c["domain"], "source": c.get("source"), "messages": msgs, "prompt_ids": ids})
    if len(picked) < n:
        raise SystemExit(f"only {len(picked)} prompts in {domains}, wanted {n}")
    return picked, dropped


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--if-rows", type=int, default=2400)
    parser.add_argument("--replay-rows", type=int, default=800)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-prompt-tokens", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    model, tok = E.load_model(DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION)
    spec = E.IFEVAL
    ifeval_ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    ifeval = set().union(*(shingles(p) for p in ifeval_ds["prompt"]))
    chats = corpus_chats(args.corpus, "train")
    random.Random(args.seed).shuffle(chats)
    taken: set[str] = set()
    if_prompts, if_dropped = pick_prompts(chats, IF_DOMAINS, args.if_rows, taken, ifeval, tok, args.max_prompt_tokens)
    rp_prompts, rp_dropped = pick_prompts(chats, REPLAY_DOMAINS, args.replay_rows, taken, ifeval, tok,
                                          args.max_prompt_tokens)
    prompts = if_prompts + rp_prompts
    print(json.dumps({"prompts": len(prompts), "if_dropped": if_dropped, "replay_dropped": rp_dropped,
                      "select_s": round(time.time() - start, 1)}), flush=True)

    # eval_fhe's prefill token cap (the reference Mamba scan needs ~0.85 MB per prefill token; 256 rows of 640 tokens
    # filled an H200). The attention score cap guards the circuit's fp32 attention, which stock ops do not run.
    settings = E.ScoreSettings(batch_size=args.batch_size, attention_score_budget=2**60)
    pad, stops = E._pad_id(model, tok), E._stop_ids(model, tok)
    config = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens, eos_token_id=stops,
                              pad_token_id=pad)
    device = E._device(model)

    def completions(batch: list[int]) -> list[list[int]]:
        """Greedy completion ids per prompt of ``batch``; a batch that runs out of memory is split in two."""
        width = max(len(prompts[i]["prompt_ids"]) for i in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, i in enumerate(batch):
            ids = prompts[i]["prompt_ids"]
            input_ids[r, width - len(ids) :] = torch.tensor(ids)
            mask[r, width - len(ids) :] = 1
        try:
            gen = model.generate(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                                 generation_config=config)
            return [gen[r, width:].tolist() for r in range(len(batch))]
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        # Split outside the handler: its traceback holds the failed forward's activations until it exits.
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({"oom_split": len(batch)}), flush=True)
        half = len(batch) // 2
        return completions(batch[:half]) + completions(batch[half:])

    path = out / "base_rollouts.jsonl"
    rows = []
    gen_start = time.time()
    with path.open("w") as f:
        for b, batch in enumerate(E._batches([len(p["prompt_ids"]) for p in prompts], settings)):
            t0 = time.time()
            for i, completion in zip(batch, completions(batch), strict=True):
                end = next((k for k, t in enumerate(completion) if t in stops), None)
                completion = completion if end is None else completion[: end + 1]
                p = prompts[i]
                row = {"domain": p["domain"], "source": p["source"], "messages": p["messages"],
                       "response": tok.decode(completion, skip_special_tokens=True).strip(),
                       "prompt_tokens": len(p["prompt_ids"]), "completion_tokens": len(completion),
                       "truncated": end is None, "ids": p["prompt_ids"] + completion}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({"batch": b, "rows": len(batch), "done": len(rows),
                              "max_completion": max(r["completion_tokens"] for r in rows[-len(batch):]),
                              "batch_s": round(time.time() - t0, 1)}), flush=True)

    def stats(sel: list[dict]) -> dict:
        lens = sorted(r["completion_tokens"] for r in sel)
        return {"rows": len(sel), "completion_tokens_mean": round(statistics.fmean(lens), 1),
                "completion_tokens_p50": lens[len(lens) // 2], "completion_tokens_p90": lens[int(0.9 * len(lens))],
                "row_tokens_mean": round(statistics.fmean(len(r["ids"]) for r in sel), 1),
                "truncated": sum(r["truncated"] for r in sel),
                "empty_response": sum(not r["response"] for r in sel),
                "think_tag_in_response": sum("<think>" in r["response"] for r in sel)}

    manifest = {
        "model": DEFAULT_BASE_MODEL, "revision": DEFAULT_BASE_REVISION, "corpus": args.corpus, "seed": args.seed,
        "decoding": "greedy, reasoning off, stock ops, eval_fhe chat rendering, left-padded batches",
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "max_prompt_tokens": args.max_prompt_tokens, "if_domains": IF_DOMAINS, "replay_domains": REPLAY_DOMAINS,
        "ifeval_overlap_check": f"{SHINGLE}-word shingles against all {len(ifeval_ds)} IFEval prompts "
                                f"({spec.repo}@{spec.revision})",
        "dropped": {"if": if_dropped, "replay": rp_dropped},
        "instruction_following": stats([r for r in rows if r["domain"] in IF_DOMAINS]),
        "replay": stats([r for r in rows if r["domain"] in REPLAY_DOMAINS]),
        "replay_by_domain": {d: sum(r["domain"] == d for r in rows) for d in REPLAY_DOMAINS},
        "file": str(path), "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "generate_s": round(time.time() - gen_start, 1), "wall_s": round(time.time() - start, 1),
    }
    (out / "rollouts_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
