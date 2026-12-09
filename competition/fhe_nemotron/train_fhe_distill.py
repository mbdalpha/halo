"""FHE-aware distillation of Nemotron-3-Nano-4B into its polynomial-circuit student.

    python competition/fhe_nemotron/train_fhe_distill.py pilot --fhe-config <circuit.json> --out <dir> \\
        [--minutes 90] [--exact-ops mamba_decay]

``pilot`` is the Day-1 gate's loop: one GPU, frozen bf16 teacher, bf16 student on Halo's AdamWBF16, forward KL on every
position plus the circuit's ``L_var``/``L_range``/``L_stab``. Alpha ramps 0 -> 1 over ``homotopy_frac`` of the steps and
then holds at 1; ``--exact-ops`` holds those op families exact throughout (a partial circuit). The checkpoint is saved
with stock ``NemotronHForCausalLM`` keys next to its ``fhe_circuit_config.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import arc_prompt, gsm8k_prompt, wikitext_windows
from competition.fhe_nemotron.patch_student import OP_FAMILIES, FHECircuitController, install_fhe_circuit
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION, FHECircuitConfig
from halo.optimizers.adamw_bf16 import AdamWBF16

# Token shares of the pilot mix, all train splits; WikiText starts past the windows the activation profile read.
MIX = {"ultrachat": 0.4, "wikitext": 0.3, "gsm8k": 0.2, "arc": 0.1}
WIKITEXT_SKIP_TOKENS = 1_000_000


@dataclass(frozen=True)
class FHELossWeights:
    var: float = 0.05
    range: float = 0.02
    stab: float = 0.10


@dataclass(frozen=True)
class HomotopySchedule:
    """Alpha ramps linearly 0 -> 1 over the first ``frac`` of ``total_steps``, then holds at 1."""

    total_steps: int
    frac: float = 0.25

    def alpha(self, step: int) -> float:
        ramp = max(1, round(self.frac * self.total_steps))
        return min(1.0, step / ramp)


def fhe_aux_loss(ctrl: FHECircuitController, weights: FHELossWeights) -> tuple[torch.Tensor, dict[str, float]]:
    """The weighted circuit losses the student's last forward recorded, and their detached values and telemetry."""
    by_family = ctrl.out_of_range_by_family()
    aux, telemetry = ctrl.collect_and_reset_aux()
    loss = weights.var * aux["var_loss"] + weights.range * aux["range_loss"] + weights.stab * aux["stab_loss"]
    return loss, {**{k: float(v.detach()) for k, v in aux.items()}, **telemetry, **by_family}


def _take(docs, max_length: int, budget: int) -> list[list[int]]:
    """One row per document, cut at ``max_length``, until ``budget`` tokens are taken. Rows are never packed: the
    first tokens of a sequence carry its massive activations, so each conversation starts its own row, as at eval."""
    rows, tokens = [], 0
    for doc in docs:
        rows.append(doc[:max_length])
        tokens += len(rows[-1])
        if tokens >= budget:
            break
    return rows


def _chat(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=False, return_dict=False)


def distill_rows(tokenizer, *, total_tokens: int, max_length: int, seed: int) -> list[list[int]]:
    """``max_length`` rows drawn from train splits in the ``MIX`` token shares, shuffled with ``seed``."""
    budget = {name: int(share * total_tokens) for name, share in MIX.items()}
    ultra = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=seed)
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=seed)
    sources = {
        "ultrachat": (_chat(tokenizer, row["messages"]) for row in ultra),
        "gsm8k": (
            _chat(tokenizer, [{"role": "user", "content": gsm8k_prompt(r["question"])},
                              {"role": "assistant", "content": r["answer"].replace("####", "The answer is")}])
            for r in gsm
        ),
        "arc": (
            _chat(tokenizer, [{"role": "user", "content": arc_prompt(r)}, {"role": "assistant", "content": r["answerKey"]}])
            for r in arc
        ),
    }
    rows = [w.tolist() for w in wikitext_windows(tokenizer, "train", budget["wikitext"], max_length,
                                                  skip_tokens=WIKITEXT_SKIP_TOKENS)]
    for name, docs in sources.items():
        rows.extend(_take(docs, max_length, budget[name]))
    random.Random(seed).shuffle(rows)
    return rows


def _lr(step: int, total: int, peak: float, warmup_frac: float) -> float:
    warmup = max(1, round(warmup_frac * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def forward_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Mean over positions of KL(teacher || student) on the full vocabulary, in fp32."""
    t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()


def pilot(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    unknown = set(args.exact_ops) - set(OP_FAMILIES)
    if unknown:
        raise SystemExit(f"--exact-ops {sorted(unknown)} not in {OP_FAMILIES}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)

    def load():
        return AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")

    teacher = load().eval().requires_grad_(False)
    student = load()
    ctrl = install_fhe_circuit(student, FHECircuitConfig.load(args.fhe_config))
    student.train()
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tokens_per_step = args.grad_accum * args.max_length
    rows = distill_rows(tokenizer, total_tokens=args.steps * tokens_per_step, max_length=args.max_length,
                        seed=args.seed)
    steps = min(args.steps, len(rows) // args.grad_accum)
    named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    optimizer = AdamWBF16(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
    )
    schedule = HomotopySchedule(steps, args.homotopy_frac)
    weights = FHELossWeights(args.var_weight, args.range_weight, args.stab_weight)
    log_path = out_dir / "train_log.jsonl"
    start = time.time()
    meta = {"args": vars(args), "steps_planned": steps, "rows": len(rows), "tokens_per_step": tokens_per_step}
    (out_dir / "pilot_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)

    step = 0
    with log_path.open("w") as log:
        for step in range(steps):
            alpha = schedule.alpha(step)
            ctrl.set_alpha(alpha, exact_ops=args.exact_ops)
            lr = _lr(step, steps, args.lr, args.warmup_frac)
            for group in optimizer.param_groups:
                group["lr"] = lr
            sums: dict[str, float] = {}
            for micro in range(args.grad_accum):
                ids = torch.tensor([rows[step * args.grad_accum + micro]], device="cuda")
                with torch.no_grad():
                    t_logits = teacher(input_ids=ids, use_cache=False).logits
                ctrl.set_collect_aux(True)
                s_logits = student(input_ids=ids, use_cache=False).logits
                ctrl.set_collect_aux(False)
                kl = forward_kl(s_logits, t_logits)
                aux_loss, aux_vals = fhe_aux_loss(ctrl, weights)
                ((kl + aux_loss) / args.grad_accum).backward()
                for k, v in {"kl": float(kl.detach()), **aux_vals}.items():
                    sums[k] = sums.get(k, 0.0) + v / args.grad_accum
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], args.max_grad_norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            elapsed = time.time() - start
            record = {"step": step, "alpha": alpha, "lr": lr, "grad_norm": grad_norm, "elapsed_s": round(elapsed, 1),
                      **{k: round(v, 6) for k, v in sums.items()}}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % args.log_every == 0:
                print(json.dumps(record), flush=True)
            if not math.isfinite(sums["kl"]):
                raise RuntimeError(f"non-finite KL at step {step}: {record}")
            if elapsed > args.minutes * 60:
                print(json.dumps({"stopped": "time budget", "step": step}), flush=True)
                break

    student.eval()
    ctrl.set_alpha(1.0, exact_ops=args.exact_ops)
    ckpt = out_dir / "checkpoint"
    ctrl.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)
    (ckpt / "exact_ops.json").write_text(json.dumps(sorted(args.exact_ops)))
    print(json.dumps({"saved": str(ckpt), "steps_done": step + 1, "wall_s": round(time.time() - start, 1),
                      "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    p.add_argument("--fhe-config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--exact-ops", nargs="*", default=[])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--minutes", type=float, default=90.0, help="stop early once training has run this long")
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--homotopy-frac", type=float, default=0.25)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--var-weight", type=float, default=FHELossWeights.var)
    p.add_argument("--range-weight", type=float, default=FHELossWeights.range)
    p.add_argument("--stab-weight", type=float, default=FHELossWeights.stab)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    pilot(args)


if __name__ == "__main__":
    main()
