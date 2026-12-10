"""Day-1 gate measurements on fixed, labelled slices until ``eval_fhe.py`` lands: WikiText-103 test perplexity,
ARC-Challenge test accuracy (letter log-prob), GSM8K test accuracy (greedy, reasoning off) and CKKS telemetry.

    python competition/fhe_nemotron/gate_eval.py --out report.json --base \\
        --circuit medium=results/gate/fhe_circuit_config_medium.json --ablation medium [--student <ckpt>]

``--base`` scores the stock model; each ``--circuit name=path`` installs that circuit at alpha=1 on the base weights
(Base-FHE) or on ``--student``; ``--ablation`` sweeps which op families run polynomial, the rest exact; ``--plaintext``
scores ``--student`` with stock ops (the plaintext check).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.patch_student import FHECircuitController, install_fhe_circuit, unwrap_fhe_circuit
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION, OP_FAMILIES, FHECircuitConfig

WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1")
GSM8K = ("openai/gsm8k", "main")
ARC = ("allenai/ai2_arc", "ARC-Challenge")
# Which op families run polynomial at each ablation step; the rest stay exact.
ABLATION_STEPS = {
    "mlp": ("mlp",),
    "+norm": ("mlp", "norm"),
    "+attn": ("mlp", "norm", "attn"),
    "+mamba": OP_FAMILIES,
    "mamba_silu": ("mamba_silu",),
    "mamba_norm": ("mamba_norm",),
    "mamba_decay": ("mamba_decay",),
    "attn": ("attn",),
    "norm": ("norm",),
    "all_but_mamba_decay": tuple(op for op in OP_FAMILIES if op != "mamba_decay"),
    "all_but_attn": tuple(op for op in OP_FAMILIES if op != "attn"),
    "norms+decay": ("norm", "mamba_norm", "mamba_decay"),
    "norms+decay+mlp": ("norm", "mamba_norm", "mamba_decay", "mlp"),
    "norms+decay+silu": ("norm", "mamba_norm", "mamba_decay", "mamba_silu"),
}
_ANSWER = re.compile(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?[\d,]*\.?\d+")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def wikitext_windows(tokenizer, split: str, max_tokens: int, seq_len: int, *, skip_tokens: int = 0) -> torch.Tensor:
    """``[N, seq_len]`` token windows: BOS, then ``seq_len - 1`` consecutive tokens of the split's joined text,
    from token ``skip_tokens`` until ``max_tokens`` text tokens are covered (a partial last window is dropped)."""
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


def gsm8k_prompt(question: str) -> str:
    return f"{question}\nSolve it step by step, then end with the line: The answer is <number>."


def arc_prompt(item: dict) -> str:
    choices = "\n".join(f"{label}. {text}" for label, text in zip(item["choices"]["label"], item["choices"]["text"]))
    return f"{item['question']}\n{choices}\nAnswer with the letter of the correct choice only."


def chat_prompt_ids(tokenizer, user: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
        return_dict=False,
    )


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def gsm8k_extract(text: str) -> str | None:
    match = _ANSWER.findall(text)
    found = match[-1] if match else (_NUMBER.findall(text) or [None])[-1]
    return None if found is None else found.replace(",", "").rstrip(".")


def _same_number(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _device(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def perplexity(
    model, windows: torch.Tensor, *, batch_size: int, score_from: int = 0, ctrl: FHECircuitController | None = None
) -> dict:
    """Mean next-token NLL over the predicted positions ``>= score_from`` of ``windows``; a position with non-finite
    logits scores log(V). With ``ctrl``, also the circuit's telemetry averaged over batches."""
    device = _device(model)
    total_nll, total_tokens, nonfinite = 0.0, 0, 0
    telemetry: list[dict] = []
    start = time.time()
    if ctrl is not None:
        ctrl.set_collect_aux(True)
    try:
        for i in range(0, windows.size(0), batch_size):
            batch = windows[i : i + batch_size].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, max(score_from - 1, 0) : -1].float()
            if ctrl is not None:
                telemetry.append(ctrl.collect_and_reset_aux()[1])
            finite = torch.isfinite(logits).all(dim=-1)
            nonfinite += int((~finite).sum())
            logits = torch.where(finite[..., None], logits, torch.zeros_like(logits))
            targets = batch[:, max(score_from, 1) :]
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            nll = torch.where(finite.reshape(-1), nll, torch.full_like(nll, math.log(logits.size(-1))))
            total_nll += float(nll.sum())
            total_tokens += nll.numel()
    finally:
        if ctrl is not None:
            ctrl.set_collect_aux(False)
            ctrl.reset_aux()
    mean = total_nll / total_tokens
    out = {
        "ppl": math.exp(min(mean, 700.0)),
        "nll": mean,
        "tokens": total_tokens,
        "nonfinite_positions": nonfinite,
        "wall_s": round(time.time() - start, 1),
    }
    if telemetry:
        out["telemetry"] = {k: float(np.mean([t[k] for t in telemetry])) for k in telemetry[0]}
    return out


@torch.no_grad()
def arc_accuracy(model, tokenizer, items: list[dict]) -> dict:
    """Argmax over the choice letters' logits at the first answer position, one unpadded row per item."""
    device = _device(model)
    start = time.time()
    correct = 0
    for item in items:
        ids = torch.tensor([chat_prompt_ids(tokenizer, arc_prompt(item))], device=device)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        letter_ids = [tokenizer.encode(label, add_special_tokens=False)[0] for label in item["choices"]["label"]]
        pick = item["choices"]["label"][int(torch.argmax(logits[letter_ids]))]
        correct += pick == item["answerKey"]
    return {"acc": correct / len(items), "correct": correct, "n": len(items), "wall_s": round(time.time() - start, 1)}


@torch.no_grad()
def greedy_generate(model, tokenizer, prompts: list[list[int]], *, max_new_tokens: int, use_cache: bool) -> list[str]:
    """Left-padded batch greedy decoding. ``use_cache=False`` reruns the whole prefix each step, so a polynomial
    student decodes through the same parallel path its perplexity is measured on."""
    device = _device(model)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg]) | {tokenizer.eos_token_id}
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
        # A finished row keeps decoding: everything after its EOS is cut below.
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


def gsm8k_accuracy(
    model, tokenizer, items: list[dict], *, max_new_tokens: int, batch_size: int, use_cache: bool
) -> dict:
    start = time.time()
    records = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        prompts = [chat_prompt_ids(tokenizer, gsm8k_prompt(it["question"])) for it in chunk]
        texts = greedy_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, use_cache=use_cache)
        for item, text in zip(chunk, texts):
            gold, got = gsm8k_gold(item["answer"]), gsm8k_extract(text)
            records.append({"gold": gold, "got": got, "ok": _same_number(got, gold), "tail": text[-160:]})
    correct = sum(r["ok"] for r in records)
    return {
        "acc": correct / len(records),
        "correct": correct,
        "n": len(records),
        "max_new_tokens": max_new_tokens,
        "use_cache": use_cache,
        "wall_s": round(time.time() - start, 1),
        "samples": records[:4],
    }


# ---------------------------------------------------------------------------
# Gate run
# ---------------------------------------------------------------------------


class Slices:
    """The fixed eval slices: the first ``n`` items of each test split, so every arm sees the same rows."""

    def __init__(self, tokenizer, *, ppl_windows: int, arc_n: int, gsm8k_n: int, seq_len: int = 1024) -> None:
        self.ppl = wikitext_windows(tokenizer, "test", ppl_windows * (seq_len - 1), seq_len)
        self.arc = list(load_dataset(*ARC, split="test").select(range(arc_n)))
        self.gsm8k = list(load_dataset(*GSM8K, split="test").select(range(gsm8k_n)))

    def describe(self) -> dict:
        return {
            "wikitext103_test": f"first {self.ppl.shape[0]} windows x {self.ppl.shape[1]} tokens (BOS + text)",
            "arc_challenge_test": f"first {len(self.arc)} items, letter log-prob argmax, chat template, reasoning off",
            "gsm8k_test": f"first {len(self.gsm8k)} items, greedy, reasoning off, 'The answer is' / last number",
        }


def score(model, tokenizer, slices: Slices, args, *, ctrl=None, use_cache: bool, gsm8k: bool = True) -> dict:
    """A circuit arm decodes without a cache (slow) on the first ``--gsm8k-n`` items; a stock-ops arm on the first
    ``--gsm8k-n-plaintext``."""
    out = {"wikitext_ppl": perplexity(model, slices.ppl, batch_size=args.ppl_batch, score_from=args.score_from,
                                      ctrl=ctrl)}
    if slices.arc:
        out["arc"] = arc_accuracy(model, tokenizer, slices.arc)
    gsm_items = slices.gsm8k[: args.gsm8k_n if ctrl is not None else args.gsm8k_n_plaintext]
    if gsm8k and gsm_items:
        out["gsm8k"] = gsm8k_accuracy(
            model, tokenizer, gsm_items, max_new_tokens=args.gsm8k_max_new_tokens,
            batch_size=args.gsm8k_batch, use_cache=use_cache,
        )
    print(json.dumps({k: v["ppl"] if "ppl" in v else v["acc"] for k, v in out.items()}), flush=True)
    return out


def load_model(path: str, revision: str | None):
    return AutoModelForCausalLM.from_pretrained(
        path, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--student", help="trained checkpoint dir; circuits then run on its weights")
    parser.add_argument("--base", action="store_true", help="score the stock base model")
    parser.add_argument("--plaintext", action="store_true", help="score --student with stock ops")
    parser.add_argument("--circuit", action="append", default=[], help="name=path to fhe_circuit_config.json")
    parser.add_argument("--exact-ops", action="append", default=[], help="name=op,op: families a circuit holds exact")
    parser.add_argument("--ablation", nargs="*", default=[], help="circuit names to sweep op families on (perplexity)")
    parser.add_argument("--score-from", type=int, default=0, help="first scored position (past a plaintext prefix)")
    parser.add_argument("--ablation-steps", nargs="+", default=list(ABLATION_STEPS))
    parser.add_argument("--no-gsm8k-for", nargs="*", default=[], help="circuit names scored without GSM8K")
    parser.add_argument("--ppl-windows", type=int, default=32)
    parser.add_argument("--ppl-batch", type=int, default=4)
    parser.add_argument("--arc-n", type=int, default=200)
    parser.add_argument("--gsm8k-n", type=int, default=64)
    parser.add_argument("--gsm8k-n-plaintext", type=int, help="GSM8K items for stock-ops arms (default: --gsm8k-n)")
    parser.add_argument("--gsm8k-batch", type=int, default=32)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.gsm8k_n_plaintext is None:
        args.gsm8k_n_plaintext = args.gsm8k_n

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    slices = Slices(tokenizer, ppl_windows=args.ppl_windows, arc_n=args.arc_n,
                    gsm8k_n=max(args.gsm8k_n, args.gsm8k_n_plaintext))
    report: dict = {"model": args.model, "student": args.student, "slices": slices.describe(), "arms": {}}

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")

    if args.base:
        base = load_model(args.model, args.revision)
        report["arms"]["base_plaintext"] = score(base, tokenizer, slices, args, use_cache=True)
        save()
        del base
    weights = args.student or args.model
    weights_rev = None if args.student else args.revision
    model = load_model(weights, weights_rev)
    if args.plaintext:
        report["arms"]["student_plaintext"] = score(model, tokenizer, slices, args, use_cache=True)
        save()
    exact_for = dict(spec.split("=", 1) for spec in args.exact_ops)
    for spec in args.circuit:
        name, path = spec.split("=", 1)
        cfg = FHECircuitConfig.load(path)
        ctrl = install_fhe_circuit(model, cfg)
        model.eval()
        # Without --exact-ops for this circuit, its own config decides which families stay exact.
        exact_ops = tuple(op for op in exact_for[name].split(",") if op) if name in exact_for else cfg.exact_ops
        ctrl.set_alpha(1.0, exact_ops=exact_ops)
        arm = f"{'student' if args.student else 'base'}_fhe_{name}"
        report["arms"][arm] = score(model, tokenizer, slices, args, ctrl=ctrl, use_cache=False,
                                    gsm8k=name not in args.no_gsm8k_for)
        report["arms"][arm]["circuit"] = {"path": path, "exact_ops": list(exact_ops), **cfg.summary.to_dict()}
        if name in args.ablation:
            ctrl.set_alpha(0.0)
            report["arms"][f"{arm}_alpha0"] = {"wikitext_ppl": perplexity(
                model, slices.ppl, batch_size=args.ppl_batch, score_from=args.score_from, ctrl=ctrl
            )}
            ablation = {}
            for step in args.ablation_steps:
                ctrl.set_alpha(1.0, exact_ops=set(OP_FAMILIES) - set(ABLATION_STEPS[step]))
                ablation[step] = perplexity(model, slices.ppl, batch_size=args.ppl_batch, score_from=args.score_from,
                                            ctrl=ctrl)
                ablation[step]["poly_ops"] = list(ABLATION_STEPS[step])
                print(json.dumps({"ablation": f"{name}:{step}", "ppl": ablation[step]["ppl"]}), flush=True)
                report.setdefault("ablation", {})[name] = ablation
                save()
        unwrap_fhe_circuit(ctrl)
        save()
    save()


if __name__ == "__main__":
    main()
