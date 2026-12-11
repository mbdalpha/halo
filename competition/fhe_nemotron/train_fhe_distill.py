"""FHE-aware distillation of Nemotron-3-Nano-4B into its polynomial-circuit student.

    python competition/fhe_nemotron/train_fhe_distill.py pilot --calibrate norm:static,exact:attn --out <dir> \\
        [--minutes 90] [--anchor-every 4]

``pilot`` is the Day-1 gate's loop: one GPU, frozen bf16 teacher, bf16 student on Halo's AdamWBF16, forward KL on every
position plus the circuit's ``L_var``/``L_range``/``L_stab``. Alpha ramps 0 -> 1 over ``homotopy_frac`` of the steps and
then holds at 1; the circuit's ``exact_ops`` stay exact throughout (a partial circuit). The circuit is either
``--fhe-config`` or calibrated on the student before training (``--calibrate``, a ``seq_calibrate.CalibrationSpec``).

Training runs the circuit exactly as it is judged: no straight-through clamps and no exact fallback outside a domain
unless ``--train-clamp`` asks for them, so a polynomial that blows up does so in training too. Every
``--anchor-every``-th micro-batch runs the student with stock ops against the same teacher (the plaintext anchor that
holds the published weights near the base model). The checkpoint is saved with stock ``NemotronHForCausalLM`` keys next
to its ``fhe_circuit_config.json``.

``--taper-norms mlp+attention`` (``schema.NORM_SITES``) ramps alpha on those norms only, TaperNorm-style, while every
other op holds alpha 1 from step 0; ``--rms-weight`` adds ``L_rms``, the squared distance of each of those norms'
normalized amplitudes ``sqrt(v) p(v)`` from 1, so a static norm's token rms collapses toward its ``1/c``.

``--corpus repo@revision`` trains on WS3's distillation corpus (its ``train`` split, one conversation per row) and
calibrates on rows of its ``calib`` split instead of the pilot's mix of public train splits.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import arc_prompt, gsm8k_prompt, wikitext_windows
from competition.fhe_nemotron.patch_student import FHECircuitController, install_fhe_circuit, unwrap_fhe_circuit
from competition.fhe_nemotron.schema import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    NORM_SITES,
    OP_FAMILIES,
    FHECircuitConfig,
)
from competition.fhe_nemotron.seq_calibrate import CalibrationSpec, calibrate_circuit, calibration_rows, corpus_chats
from halo.optimizers.adamw_bf16 import AdamWBF16

# Token shares of the pilot mix, all train splits; WikiText starts past the windows the activation profile read.
MIX = {"ultrachat": 0.4, "wikitext": 0.3, "gsm8k": 0.2, "arc": 0.1}
WIKITEXT_SKIP_TOKENS = 1_000_000


@dataclass(frozen=True)
class FHELossWeights:
    var: float = 0.05
    range: float = 0.02
    stab: float = 0.10
    rms: float = 0.0


@dataclass(frozen=True)
class HomotopySchedule:
    """Alpha ramps linearly 0 -> 1 over the first ``frac`` of ``total_steps``, then holds at 1 (from step 0 when
    ``frac`` is 0)."""

    total_steps: int
    frac: float = 0.25

    def alpha(self, step: int) -> float:
        if self.frac <= 0:
            return 1.0
        ramp = max(1, round(self.frac * self.total_steps))
        return min(1.0, step / ramp)


def fhe_aux_loss(ctrl: FHECircuitController, weights: FHELossWeights) -> tuple[torch.Tensor, dict[str, float]]:
    """The weighted circuit losses the student's last forward recorded, and their detached values and telemetry."""
    by_family = ctrl.out_of_range_by_family()
    aux, telemetry = ctrl.collect_and_reset_aux()
    loss = (weights.var * aux["var_loss"] + weights.range * aux["range_loss"] + weights.stab * aux["stab_loss"]
            + weights.rms * aux["rms_loss"])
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


def corpus_rows(tokenizer, corpus: str, *, n: int, max_length: int, seed: int, skip: int = 0,
                domains: tuple[str, ...] = ()) -> list[list[int]]:
    """``n`` conversations of the corpus's train split in a seeded order, one per row, cut at ``max_length``: past the
    first ``skip`` of that order (rows an earlier run with the same seed trained on), and only ``domains`` if given."""
    chats = corpus_chats(corpus, "train")
    random.Random(seed).shuffle(chats)
    chats = [c for c in chats[skip:] if not domains or c["domain"] in domains]
    return [_chat(tokenizer, c["messages"])[:max_length] for c in chats[:n]]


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


class Circuit:
    """The student's circuit: ``fhe_config`` installed as is, or calibrated on the student with ``spec`` on the padded
    ``rows`` and recalibrated on its current weights by ``recalibrate``. ``tapered`` are the ``taper_norms`` norms of
    the current circuit, each recording ``L_rms``; a calibration fits them at ``taper_alpha``."""

    def __init__(self, student, out_dir: Path, *, spec: CalibrationSpec | None = None, rows=None,
                 fhe_config: FHECircuitConfig | None = None, train_clamp: bool = False,
                 taper_norms: Sequence[str] = (), taper_alpha: float = 1.0) -> None:
        if (spec is None) == (fhe_config is None):
            raise ValueError("pass exactly one of spec (with rows) and fhe_config")
        self.student, self.out_dir, self.spec, self.rows = student, out_dir, spec, rows
        self.train_clamp, self.taper_norms = train_clamp, tuple(taper_norms)
        self.tapered: list = []
        if spec is not None:
            self._use(self._calibrate("init", taper_alpha))
        else:
            self._use(install_fhe_circuit(student, fhe_config, train_safety_clamp=train_clamp))

    def _use(self, ctrl: FHECircuitController) -> None:
        self.ctrl = ctrl
        sites = ctrl.norm_sites()
        self.tapered = [mod for site in self.taper_norms for mod in sites[site]]
        for mod in self.tapered:
            mod.rms_anchor = True

    def _calibrate(self, tag: str, taper_alpha: float) -> FHECircuitController:
        ctrl, sites = calibrate_circuit(self.student, self.spec, *self.rows,
                                        site_alpha={site: taper_alpha for site in self.taper_norms})
        ctrl.set_train_safety_clamp(self.train_clamp)
        ctrl.config.save(self.out_dir / f"fhe_circuit_config_{tag}.json")
        (self.out_dir / f"calibration_sites_{tag}.json").write_text(
            json.dumps({"spec": asdict(self.spec), "sites": sites}) + "\n")
        print(json.dumps({"calibrated": tag, **ctrl.config.summary.to_dict()}), flush=True)
        return ctrl

    def set_alpha(self, alpha: float) -> None:
        """Run the circuit at ``alpha``: every op, or with tapered norms only those, every other op at 1."""
        if not self.tapered:
            self.ctrl.set_alpha(alpha)
            return
        self.ctrl.set_alpha(1.0)
        for mod in self.tapered:
            mod.alpha = alpha

    def recalibrate(self, tag: str, taper_alpha: float) -> None:
        """Refit every op downstream of itself on the student's current weights (they share the parameters, so the
        optimizer is unaffected), with the tapered norms at ``taper_alpha``. A refit that meets non-finite values
        keeps the previous circuit."""
        cfg = self.ctrl.config
        self.ctrl.unwrap_fhe_circuit()
        try:
            self._use(self._calibrate(tag, taper_alpha))
        except (RuntimeError, ValueError) as exc:
            unwrap_fhe_circuit(self.student)
            print(json.dumps({"recalibration_failed": tag, "error": repr(exc)[:300]}), flush=True)
            self._use(install_fhe_circuit(self.student, cfg, train_safety_clamp=self.train_clamp))

    @contextmanager
    def stock_modules(self) -> Iterator[FHECircuitConfig]:
        """Yield the circuit's config at alpha 1 with the student on its stock ``NemotronH`` modules, then reinstall
        the circuit from that config (the same parameters, so the optimizer is unaffected)."""
        self.set_alpha(1.0)
        cfg = self.ctrl.sync_config_from_modules()
        self.ctrl.unwrap_fhe_circuit()
        try:
            yield cfg
        finally:
            self._use(install_fhe_circuit(self.student, cfg, train_safety_clamp=self.train_clamp))


def save(ctrl: FHECircuitController, tokenizer, ckpt: Path) -> None:
    """Stock ``NemotronHForCausalLM`` weights, tokenizer and the current circuit (alpha 1) into ``ckpt``."""
    ctrl.set_alpha(1.0)
    ctrl.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)
    print(json.dumps({"checkpoint": str(ckpt)}), flush=True)


def pilot(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    unknown = set(args.exact_ops) - set(OP_FAMILIES)
    if unknown:
        raise SystemExit(f"--exact-ops {sorted(unknown)} not in {OP_FAMILIES}")
    if bool(args.calibrate) == bool(args.fhe_config):
        raise SystemExit("pass exactly one of --fhe-config and --calibrate")
    if args.recalibrate_at and not args.calibrate:
        raise SystemExit("--recalibrate-at needs --calibrate")
    if args.anchor_every and args.circuit_every:
        raise SystemExit("pass at most one of --anchor-every and --circuit-every")
    args.taper_norms = [site for site in args.taper_norms.split("+") if site]
    unknown = set(args.taper_norms) - set(NORM_SITES)
    if unknown:
        raise SystemExit(f"--taper-norms {sorted(unknown)} not in {NORM_SITES}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)

    def load(path: str | None = None):
        return AutoModelForCausalLM.from_pretrained(
            path or args.model, revision=None if path else args.revision, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")

    teacher = load().eval().requires_grad_(False)
    student = load(args.init)
    if args.calibrate:
        # a tapered norm starts the ramp at alpha 0, and calibrates there
        circuit = Circuit(student, out_dir, spec=CalibrationSpec.parse(args.calibrate),
                          rows=calibration_rows(tokenizer, corpus=args.corpus, corpus_rows=args.calib_rows),
                          train_clamp=args.train_clamp, taper_norms=args.taper_norms,
                          taper_alpha=0.0 if args.homotopy_frac > 0 else 1.0)
    else:
        fhe_cfg = FHECircuitConfig.load(args.fhe_config)
        if args.exact_ops:
            fhe_cfg.exact_ops = sorted(args.exact_ops)
        circuit = Circuit(student, out_dir, fhe_config=fhe_cfg, train_clamp=args.train_clamp,
                          taper_norms=args.taper_norms)
    student.train()
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tokens_per_step = args.grad_accum * args.max_length
    if args.rows_jsonl:
        with open(args.rows_jsonl, encoding="utf-8") as f:
            rows = [json.loads(line)["ids"][: args.max_length] for line in f]
        random.Random(args.seed).shuffle(rows)
    elif args.corpus:
        rows = corpus_rows(tokenizer, args.corpus, n=args.steps * args.grad_accum, max_length=args.max_length,
                           seed=args.seed, skip=args.skip_rows, domains=tuple(args.domains))
    else:
        rows = distill_rows(tokenizer, total_tokens=args.steps * tokens_per_step, max_length=args.max_length,
                            seed=args.seed)
    steps = min(args.steps, len(rows) // args.grad_accum)
    named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    optimizer = AdamWBF16(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
    )
    schedule = HomotopySchedule(steps, args.homotopy_frac)
    recal_steps = {round(f * steps): f"step{round(f * steps)}" for f in args.recalibrate_at}
    weights = FHELossWeights(args.var_weight, args.range_weight, args.stab_weight, args.rms_weight)
    log_path = out_dir / "train_log.jsonl"
    start = time.time()
    meta = {"args": vars(args), "steps_planned": steps, "rows": len(rows), "tokens_per_step": tokens_per_step,
            "row_tokens": sum(len(r) for r in rows[: steps * args.grad_accum])}
    (out_dir / "pilot_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)

    step, bad_steps, total_skipped, auto_recals = 0, 0, 0, 0
    with log_path.open("w") as log:
        for step in range(steps):
            if step in recal_steps:
                circuit.recalibrate(recal_steps[step], schedule.alpha(step))
            ctrl = circuit.ctrl
            alpha = schedule.alpha(step)
            lr = _lr(step, steps, args.lr, args.warmup_frac)
            for group in optimizer.param_groups:
                group["lr"] = lr
            sums: dict[str, float] = {}
            counts: dict[str, int] = {}
            for micro in range(args.grad_accum):
                if args.circuit_every:
                    anchor = micro % args.circuit_every != args.circuit_every - 1
                else:
                    anchor = args.anchor_every > 0 and micro % args.anchor_every == args.anchor_every - 1
                ids = torch.tensor([rows[step * args.grad_accum + micro]], device="cuda")
                with torch.no_grad():
                    t_logits = teacher(input_ids=ids, use_cache=False).logits
                if anchor:
                    # Stock ops: every family exact, no circuit losses.
                    ctrl.set_alpha(0.0)
                    kl = forward_kl(student(input_ids=ids, use_cache=False).logits, t_logits)
                    (args.anchor_weight * kl / args.grad_accum).backward()
                    values = {"kl_plain": float(kl.detach())}
                else:
                    circuit.set_alpha(alpha)
                    ctrl.set_collect_aux(True)
                    s_logits = student(input_ids=ids, use_cache=False).logits
                    ctrl.set_collect_aux(False)
                    kl = forward_kl(s_logits, t_logits)
                    aux_loss, aux_vals = fhe_aux_loss(ctrl, weights)
                    loss = kl + aux_loss
                    if not torch.isfinite(loss):
                        # The unclamped circuit blew up on this row: no gradient from it, counted in the log.
                        sums["nonfinite_rows"] = sums.get("nonfinite_rows", 0.0) + 1.0
                        counts["nonfinite_rows"] = 1
                        continue
                    (loss / args.grad_accum).backward()
                    values = {"kl": float(kl.detach()), **aux_vals}
                for k, v in values.items():
                    sums[k] = sums.get(k, 0.0) + v
                    counts[k] = counts.get(k, 0) + 1
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], args.max_grad_norm))
            if math.isfinite(grad_norm):
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            elapsed = time.time() - start
            means = {k: round(sums[k] / counts[k], 6) for k in sums}
            skipped = int(sums.get("nonfinite_rows", 0))
            bad_steps = bad_steps + 1 if ("kl" not in means or not math.isfinite(grad_norm)) else 0
            record = {"step": step, "alpha": alpha, "lr": lr, "grad_norm": grad_norm, "elapsed_s": round(elapsed, 1),
                      **means}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % args.log_every == 0:
                print(json.dumps(record), flush=True)
            if bad_steps and args.calibrate and auto_recals < args.max_auto_recalibrations:
                # Training moved the activations past the circuit's domains: refit it on the current weights.
                auto_recals += 1
                bad_steps = 0
                circuit.recalibrate(f"auto{step}", alpha)
            if bad_steps >= 5 or not math.isfinite(means.get("kl_plain", 0.0)):
                raise RuntimeError(f"circuit non-finite on every row for {bad_steps} steps, or stock ops: {record}")
            total_skipped += skipped
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < steps:
                save(circuit.ctrl, tokenizer, out_dir / f"checkpoint-step{step + 1}")
            if elapsed > args.minutes * 60:
                print(json.dumps({"stopped": "time budget", "step": step}), flush=True)
                break

    student.eval()
    ckpt = out_dir / "checkpoint"
    save(circuit.ctrl, tokenizer, ckpt)
    print(json.dumps({"saved": str(ckpt), "steps_done": step + 1, "nonfinite_rows_skipped": total_skipped,
                      "auto_recalibrations": auto_recals,
                      "wall_s": round(time.time() - start, 1),
                      "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    p.add_argument("--fhe-config", help="a calibrated circuit to install as is")
    p.add_argument("--calibrate", help="calibrate the circuit on the student first: a seq_calibrate CalibrationSpec")
    p.add_argument("--out", required=True)
    p.add_argument("--corpus", help="train on this Hub dataset (repo@revision): its train split, and with --calibrate "
                                    "its calib split; default: the pilot's mix of public train splits")
    p.add_argument("--rows-jsonl", help="train on these token-id rows (JSONL, an ``ids`` list per line) in a seeded "
                                        "order instead of the corpus train split (--corpus still sets calibration)")
    p.add_argument("--calib-rows", type=int, default=128, help="with --corpus: calib-split rows drawn across domains")
    p.add_argument("--save-every", type=int, default=0, help="also save a checkpoint every this many steps")
    p.add_argument("--exact-ops", nargs="*", default=[], help="with --fhe-config: op families held exact")
    p.add_argument("--train-clamp", action="store_true", help="straight-through clamps and exact out-of-domain norms")
    p.add_argument("--anchor-every", type=int, default=0, help="every k-th micro-batch runs stock ops (0: never)")
    p.add_argument("--circuit-every", type=int, default=0,
                   help="every k-th micro-batch runs the circuit and the others stock ops (instead of --anchor-every)")
    p.add_argument("--anchor-weight", type=float, default=1.0)
    p.add_argument("--init", help="start the student from this local checkpoint; the teacher stays --model")
    p.add_argument("--domains", nargs="*", default=[], help="with --corpus: train only on rows of these domains")
    p.add_argument("--skip-rows", type=int, default=0,
                   help="with --corpus: skip this many rows of the seeded order (an earlier run's rows)")
    p.add_argument("--recalibrate-at", type=float, nargs="*", default=[],
                   help="fractions of the run at which to recalibrate the circuit on the student (needs --calibrate)")
    p.add_argument("--max-auto-recalibrations", type=int, default=0,
                   help="with --calibrate: recalibrate after a step whose every circuit row was non-finite, this often")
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
    p.add_argument("--rms-weight", type=float, default=FHELossWeights.rms,
                   help="weight of L_rms on the --taper-norms norms")
    p.add_argument("--taper-norms", default="",
                   help="+-joined norm sites (schema.NORM_SITES) whose alpha alone follows the homotopy ramp")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    pilot(args)


if __name__ == "__main__":
    main()
