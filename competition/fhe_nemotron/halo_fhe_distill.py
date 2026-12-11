"""FHE-circuit distillation on Halo: ``train_fhe_distill.py pilot``'s recipe run by Halo's teacher-distillation trainer,
model loaders, AdamWBF16 and checkpoint writer from one YAML config, on one GPU.

    python -m competition.fhe_nemotron.halo_fhe_distill competition/fhe_nemotron/configs/halo_fhe_nemotron4b.yaml
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback

from competition.fhe_nemotron.seq_calibrate import CalibrationSpec, calibration_rows
from competition.fhe_nemotron.train_fhe_distill import (
    Circuit,
    FHELossWeights,
    HomotopySchedule,
    corpus_rows,
    fhe_aux_loss,
)
from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.runtime.collectives import barrier
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from scripts.training.distillation.teacher_distill import (
    _load_distill_teacher,
    _load_teacher_metadata,
    _text_distill_collator,
)

logger = logging.getLogger(__name__)

# The circuit's per-row values the trainer logs; telemetry keyed by op family varies with the circuit, so it stays out.
LOGGED_AUX = (
    "var_loss",
    "range_loss",
    "stab_loss",
    "median_var_ratio",
    "p99_var_ratio",
    "out_of_range_norm_frac",
    "out_of_range_act_frac",
)
# Steps in a row whose every circuit row was non-finite, past the automatic recalibrations, before the run raises.
MAX_BAD_STEPS = 5


@dataclass
class FHECircuitArguments:
    """The student's circuit and its schedule: ``train_fhe_distill.py pilot``'s flags of the same names, ``fhe_``
    prefixed."""

    fhe_corpus: str = field(
        metadata={"help": "Hub dataset repo@revision: its train split gives the rows, its calib split calibrates."}
    )
    fhe_calibrate: str = field(
        metadata={"help": "The circuit, a seq_calibrate.CalibrationSpec, calibrated on the student before step 0."}
    )
    fhe_calib_rows: int = field(default=64, metadata={"help": "Calib-split rows the circuit is fitted on."})
    fhe_anchor_every: int = field(
        default=2, metadata={"help": "Every k-th micro-batch of a step runs stock ops, the plaintext anchor (0: none)."}
    )
    fhe_anchor_weight: float = field(default=1.0, metadata={"help": "Weight of an anchor micro-batch's loss."})
    fhe_homotopy_frac: float = field(
        default=0.0, metadata={"help": "Alpha ramps 0 -> 1 over this share of max_steps, then holds (0: 1 throughout)."}
    )
    fhe_recalibrate_at: list[float] = field(
        default_factory=list, metadata={"help": "Shares of max_steps at whose start the circuit is refitted."}
    )
    fhe_max_auto_recalibrations: int = field(
        default=0, metadata={"help": "Refits after a step whose every circuit row was non-finite, at most this often."}
    )
    fhe_var_weight: float = field(default=FHELossWeights.var, metadata={"help": "Weight of L_var."})
    fhe_range_weight: float = field(default=FHELossWeights.range, metadata={"help": "Weight of L_range."})
    fhe_stab_weight: float = field(default=FHELossWeights.stab, metadata={"help": "Weight of L_stab."})

    def __post_init__(self) -> None:
        self.spec = CalibrationSpec.parse(self.fhe_calibrate)
        if self.fhe_anchor_every < 0 or self.fhe_calib_rows < 1 or self.fhe_max_auto_recalibrations < 0:
            raise ValueError("fhe_anchor_every and fhe_max_auto_recalibrations must be >= 0, fhe_calib_rows >= 1")
        if not 0.0 <= self.fhe_homotopy_frac <= 1.0 or any(not 0.0 < f < 1.0 for f in self.fhe_recalibrate_at):
            raise ValueError("fhe_homotopy_frac must lie in [0, 1] and every fhe_recalibrate_at share in (0, 1)")
        if min(self.fhe_anchor_weight, self.fhe_var_weight, self.fhe_range_weight, self.fhe_stab_weight) < 0:
            raise ValueError("the fhe_*_weight values must be >= 0")

    @property
    def loss_weights(self) -> FHELossWeights:
        return FHELossWeights(self.fhe_var_weight, self.fhe_range_weight, self.fhe_stab_weight)


class FHECircuitSchedule(TrainerCallback):
    """The circuit's per-step schedule: alpha, the anchor micro-batches, the scheduled and automatic recalibrations,
    and ``fhe_steps.jsonl`` in ``output_dir``, one line per step with its alpha, wall time, circuit rows and peak
    memory."""

    def __init__(self, circuit: Circuit, fhe_args: FHECircuitArguments) -> None:
        self.circuit, self.fhe_args = circuit, fhe_args
        self.alpha = 1.0
        self._micro = self._circuit_rows = self._nonfinite_rows = 0
        self._bad_steps = self._auto_recalibrations = 0
        self._recalibrated: str | None = None
        self._started = 0.0

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        self._homotopy = HomotopySchedule(state.max_steps, self.fhe_args.fhe_homotopy_frac)
        self._recalibrations = {
            round(share * state.max_steps): f"step{round(share * state.max_steps)}"
            for share in self.fhe_args.fhe_recalibrate_at
        }
        self._log = Path(args.output_dir) / "fhe_steps.jsonl"

    def on_step_begin(self, args, state, control, **kwargs) -> None:
        self.alpha = self._homotopy.alpha(state.global_step)
        self._recalibrated = self._recalibrations.get(state.global_step)
        if self._recalibrated:
            self.circuit.recalibrate(self._recalibrated, self.alpha)
        self._micro = self._circuit_rows = self._nonfinite_rows = 0
        self._started = time.perf_counter()

    def next_micro_is_anchor(self) -> bool:
        """Whether the step's next micro-batch runs stock ops; counts it."""
        every = self.fhe_args.fhe_anchor_every
        anchor = every > 0 and self._micro % every == every - 1
        self._micro += 1
        return anchor

    def record_circuit_row(self, finite: bool) -> None:
        self._circuit_rows += 1
        self._nonfinite_rows += not finite

    def on_step_end(self, args, state, control, **kwargs) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        bad = self._circuit_rows > 0 and self._nonfinite_rows == self._circuit_rows
        self._bad_steps = self._bad_steps + 1 if bad else 0
        record = {
            "step": state.global_step,
            "alpha": self.alpha,
            "step_s": round(time.perf_counter() - self._started, 3),
            "circuit_rows": self._circuit_rows,
            "nonfinite_rows": self._nonfinite_rows,
            "recalibrated": self._recalibrated,
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
        }
        if is_global_main_process():
            with self._log.open("a") as log:
                log.write(json.dumps(record) + "\n")
        if self._bad_steps and self._auto_recalibrations < self.fhe_args.fhe_max_auto_recalibrations:
            # Training moved the activations past the circuit's domains: refit it on the current weights.
            self._auto_recalibrations += 1
            self._bad_steps = 0
            self.circuit.recalibrate(f"auto{state.global_step}", self.alpha)
        if self._bad_steps >= MAX_BAD_STEPS:
            raise RuntimeError(
                f"The circuit was non-finite on every row for {self._bad_steps} steps in a row after "
                f"{self._auto_recalibrations} automatic recalibrations: {record}. Raise fhe_max_auto_recalibrations or "
                f"lower learning_rate."
            )


class FHECircuitDistillationTrainer(DistributedTeacherDistillationTrainer):
    """Teacher distillation of a student that runs its FHE circuit, calibrated (``fhe_calibrate``) once the trainer has
    placed the student. A training micro-batch runs either stock ops at alpha 0, the plaintext anchor, its loss times
    ``fhe_anchor_weight``, or the circuit at the schedule's alpha, its loss plus the weighted ``L_var``, ``L_range`` and
    ``L_stab``; a circuit row with a non-finite loss adds no gradient. ``kl`` and ``kl_plain`` log each mode's
    distillation loss. A save writes stock ``NemotronHForCausalLM`` weights beside ``fhe_circuit_config.json``."""

    def __init__(self, *args, fhe_args: FHECircuitArguments, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        out_dir = Path(self.args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = calibration_rows(self.processing_class, corpus=fhe_args.fhe_corpus, corpus_rows=fhe_args.fhe_calib_rows)
        self.circuit = Circuit(self.model, out_dir, spec=fhe_args.spec, rows=rows)
        self.fhe_schedule = FHECircuitSchedule(self.circuit, fhe_args)
        self.add_callback(self.fhe_schedule)
        self.fhe_loss_weights = fhe_args.loss_weights
        self.fhe_anchor_weight = fhe_args.fhe_anchor_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs or not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if self.fhe_schedule.next_micro_is_anchor():
            self.circuit.ctrl.set_alpha(0.0)
            kl = super().compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            if not torch.isfinite(kl):
                raise RuntimeError(f"Stock ops gave a non-finite loss at step {self.state.global_step}.")
            self.store_metrics({"kl_plain": kl.detach()})
            return self.fhe_anchor_weight * kl

        ctrl = self.circuit.ctrl
        self.circuit.set_alpha(self.fhe_schedule.alpha)
        ctrl.set_collect_aux(True)
        try:
            kl = super().compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        finally:
            ctrl.set_collect_aux(False)
        aux_loss, aux = fhe_aux_loss(ctrl, self.fhe_loss_weights)
        loss = kl + aux_loss
        finite = bool(torch.isfinite(loss))
        self.fhe_schedule.record_circuit_row(finite)
        self.store_metrics({"alpha": self.fhe_schedule.alpha, "nonfinite_rows": float(not finite)})
        if not finite:
            # The unclamped circuit blew up on this row, as it would when judged: no gradient from it.
            return loss.new_zeros((), requires_grad=True)
        self.store_metrics({"kl": kl.detach(), **{key: aux[key] for key in LOGGED_AUX}})
        return loss

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        output_dir = output_dir or self.args.output_dir
        with self.circuit.stock_modules() as circuit_config:
            super().save_model(output_dir, _internal_call)
        if is_global_main_process():
            circuit_config.save(Path(output_dir) / "fhe_circuit_config.json")


def main() -> None:
    args, training_config, model_config, dist_args, fhe_args = parse_script_args(
        TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments,
        FHECircuitArguments,
    )
    if get_global_world_size() != 1:
        raise ValueError(
            "FHE circuit distillation runs one process on one GPU: the circuit replaces the student's modules after "
            "the trainer places it, which an FSDP2 wrap would not follow. Launch it with python, not torchrun."
        )
    if model_config.use_peft:
        raise ValueError("FHE circuit distillation trains the full student; set use_peft: false.")
    if training_config.max_steps <= 0:
        raise ValueError("Set max_steps: the run reads that many steps' rows of fhe_corpus's train split.")

    context = init_training_script(
        args, training_config, model_config, dist_args, script_prefix="fhe-distill",
        trainer_cls=FHECircuitDistillationTrainer,
    )
    if context.resume_checkpoint is not None:
        raise ValueError(
            f"Found {context.resume_checkpoint} to resume from, which this run cannot: it calibrates the circuit on the "
            f"student at its start. Point output_dir at an empty directory."
        )
    teacher_tokenizer, teacher_config = _load_teacher_metadata(args=args, model_config=model_config)
    attn_default = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, companion_configs=(teacher_config,)
    )
    policy = load_policy_model(context, training_config, model_config, args, vlm_run=False, attn_default=attn_default)
    student = policy.model
    tokenizer = apply_max_length(training_config, args, student, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, vlm_run=False)
    teacher = _load_distill_teacher(
        args=args, model_config=model_config, training_config=training_config, requested_attn=attn_default,
        is_vlm=False, local_rank=context.local_rank,
    )

    # Every token of a row is distilled, as in the pilot: labels are the row itself, never prompt-masked.
    rows = corpus_rows(
        tokenizer, fhe_args.fhe_corpus, max_length=training_config.max_length, seed=training_config.seed,
        n=training_config.max_steps * training_config.gradient_accumulation_steps
        * training_config.per_device_train_batch_size,
    )
    train_dataset = Dataset.from_dict({"input_ids": rows, "labels": rows})
    callbacks = configure_balancing_and_build_callbacks(args, training_config, student, context)
    barrier()

    trainer = FHECircuitDistillationTrainer(
        student_model=student,
        teacher_model=teacher,
        teacher_tokenizer=teacher_tokenizer,
        args=training_config,
        train_dataset=train_dataset,
        data_collator=_text_distill_collator(args, tokenizer, student.config, student.generation_config),
        processing_class=processing_class,
        callbacks=callbacks,
        fhe_args=fhe_args,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="FHE circuit distillation")


if __name__ == "__main__":
    with_distributed_teardown(main)()
