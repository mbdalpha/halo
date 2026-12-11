"""``FHECircuitDistillationTrainer`` and its recipe: the YAML is the 028bf61e run's configuration, the schedule ramps alpha,
anchors and recalibrates as the pilot did, a circuit micro-batch adds the weighted circuit losses to Halo's KL, an
anchor micro-batch runs stock ops, and a save writes stock weights beside the circuit. Runs in the Halo image."""

import copy
import dataclasses
import json
import types
from pathlib import Path

import pytest
import torch
import yaml
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

import halo.trainers.distillation.teacher_distillation as teacher_distillation
from competition.fhe_nemotron.halo_fhe_distill import (
    FHECircuitArguments,
    FHECircuitDistillationTrainer,
    FHECircuitSchedule,
)
from competition.fhe_nemotron.schema import FHECircuitConfig
from competition.fhe_nemotron.tests.test_poly_ops import _stock_nemotron_h
from competition.fhe_nemotron.train_fhe_distill import Circuit, FHELossWeights
from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer

FHE_DIR = Path(__file__).resolve().parents[1]
RECIPE = FHE_DIR / "configs" / "halo_fhe_nemotron4b.yaml"
RUN_028 = FHE_DIR / "results" / "full" / "train" / "pilot-meta.json"
P1 = "norm:soft,norm_margin:3,group_margin:15,norm_deg:15,norm_newton:1,exact:attn+mlp+mamba_silu"
# P1's norms at degree 3 with no Newton step: on the tiny model P1 itself moves the logits by a KL of ~1e-8, too
# little to tell the circuit from stock ops.
COARSE_P1 = "norm:soft,norm_margin:3,group_margin:15,norm_deg:3,exact:attn+mlp+mamba_silu"
# Softplus(dt_bias) well above 0.1, where alpha 0 equals the stock mixer (test_poly_ops).
DT_BIAS = torch.linspace(0.0, 2.0, 8)


def _fhe_args(**overrides) -> FHECircuitArguments:
    return FHECircuitArguments(**{"fhe_corpus": "org/corpus@rev", "fhe_calibrate": P1, **overrides})


def test_recipe_is_the_028bf61e_run():
    types_ = (TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments,
              FHECircuitArguments)
    parser = HaloArgumentParser(types_)
    # A CUDA-less host builds the training config only with these; the recipe itself keeps bf16.
    script, training, model, _, fhe = parser.parse_dict(
        parser.load_values([str(RECIPE), "--use_cpu=true", "--bf16=false"])
    )
    run = json.loads(RUN_028.read_text())["args"]

    assert yaml.safe_load(RECIPE.read_text())["bf16"] is True
    assert (model.model_name_or_path, model.model_revision) == (run["model"], run["revision"])
    assert (script.teacher_model, script.teacher_model_revision) == (run["model"], run["revision"])
    assert model.attn_implementation == "sdpa"
    assert not script.train_on_completions_only
    assert (training.distill_loss, training.distill_alpha, training.distill_temperature) == ("kl_divergence", 1.0, 1.0)
    assert training.max_steps == run["steps"]
    assert training.per_device_train_batch_size == 1
    assert training.gradient_accumulation_steps == run["grad_accum"]
    assert training.max_length == run["max_length"]
    assert training.train_sampling_strategy == "sequential"
    assert training.seed == run["seed"]
    assert training.learning_rate == run["lr"]
    assert (training.lr_scheduler_type, training.warmup_steps) == ("cosine", run["warmup_frac"])
    # The pilot's AdamWBF16: betas (0.9, 0.95), no weight decay.
    assert (training.adam_beta1, training.adam_beta2, training.weight_decay) == (0.9, 0.95, 0.0)
    assert training.max_grad_norm == run["max_grad_norm"]
    assert not training.gradient_checkpointing and not run["gradient_checkpointing"]
    assert (training.save_steps, training.save_only_model) == (500, True)

    assert (fhe.fhe_corpus, fhe.fhe_calibrate, fhe.fhe_calib_rows) == (run["corpus"], run["calibrate"], run["calib_rows"])
    assert (fhe.fhe_anchor_every, fhe.fhe_anchor_weight) == (run["anchor_every"], run["anchor_weight"])
    assert fhe.fhe_homotopy_frac == run["homotopy_frac"]
    assert fhe.fhe_recalibrate_at == run["recalibrate_at"]
    assert fhe.fhe_max_auto_recalibrations == run["max_auto_recalibrations"]
    assert fhe.loss_weights == FHELossWeights(run["var_weight"], run["range_weight"], run["stab_weight"])
    assert not run["train_clamp"] and not run["exact_ops"] and run["fhe_config"] is None


@pytest.mark.parametrize(
    "overrides",
    [{"fhe_calibrate": "norm:soft,no_such_key:1"}, {"fhe_homotopy_frac": 1.5}, {"fhe_recalibrate_at": [1.0]},
     {"fhe_anchor_every": -1}, {"fhe_var_weight": -0.1}],
)
def test_malformed_circuit_arguments_are_refused(overrides):
    with pytest.raises(ValueError):
        _fhe_args(**overrides)


class _RecordingCircuit:
    def __init__(self):
        self.recalibrations: list[tuple[str, float]] = []

    def recalibrate(self, tag: str, alpha: float) -> None:
        self.recalibrations.append((tag, alpha))


def _schedule(tmp_path, max_steps: int, **overrides) -> tuple[FHECircuitSchedule, _RecordingCircuit, types.SimpleNamespace]:
    circuit = _RecordingCircuit()
    schedule = FHECircuitSchedule(circuit, _fhe_args(**overrides))
    args = types.SimpleNamespace(output_dir=str(tmp_path))
    schedule.on_train_begin(args, types.SimpleNamespace(max_steps=max_steps, global_step=0), None)
    return schedule, circuit, args


def _run_step(schedule, args, step: int, micro_batches: int, finite: bool = True) -> list[bool]:
    """The anchor flag of each micro-batch of step ``step``; circuit rows are recorded ``finite``."""
    schedule.on_step_begin(args, types.SimpleNamespace(global_step=step), None)
    anchors = []
    for _ in range(micro_batches):
        anchors.append(schedule.next_micro_is_anchor())
        if not anchors[-1]:
            schedule.record_circuit_row(finite)
    schedule.on_step_end(args, types.SimpleNamespace(global_step=step + 1), None)
    return anchors


def test_alpha_ramps_over_the_homotopy_share_and_recalibrates_on_schedule(tmp_path):
    schedule, circuit, args = _schedule(tmp_path, 8, fhe_homotopy_frac=0.5, fhe_recalibrate_at=[0.25, 0.5, 0.75])
    alphas = []
    for step in range(8):
        _run_step(schedule, args, step, micro_batches=2)
        alphas.append(schedule.alpha)
    assert alphas == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0]
    assert circuit.recalibrations == [("step2", 0.5), ("step4", 1.0), ("step6", 1.0)]
    logged = [json.loads(line) for line in (tmp_path / "fhe_steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in logged] == list(range(1, 9))
    assert [r["recalibrated"] for r in logged] == [None, None, "step2", None, "step4", None, "step6", None]
    assert [r["alpha"] for r in logged] == alphas


def test_alpha_holds_at_one_without_a_homotopy_share(tmp_path):
    schedule, _, args = _schedule(tmp_path, 4)
    for step in range(4):
        _run_step(schedule, args, step, micro_batches=2)
        assert schedule.alpha == 1.0


def test_every_kth_micro_batch_of_each_step_is_an_anchor(tmp_path):
    schedule, _, args = _schedule(tmp_path, 3, fhe_anchor_every=2)
    # 16 micro-batches a step, as in the recipe: odd ones are anchors, and the count restarts every step.
    for step in range(2):
        assert _run_step(schedule, args, step, micro_batches=16) == [i % 2 == 1 for i in range(16)]
    assert _run_step(schedule, args, 2, micro_batches=3) == [False, True, False]
    schedule, _, args = _schedule(tmp_path, 1, fhe_anchor_every=0)
    assert _run_step(schedule, args, 0, micro_batches=4) == [False] * 4


def test_steps_with_only_nonfinite_circuit_rows_recalibrate_then_raise(tmp_path):
    schedule, circuit, args = _schedule(tmp_path, 20, fhe_max_auto_recalibrations=2)
    _run_step(schedule, args, 0, micro_batches=4, finite=False)
    _run_step(schedule, args, 1, micro_batches=4, finite=True)
    _run_step(schedule, args, 2, micro_batches=4, finite=False)
    assert [tag for tag, _ in circuit.recalibrations] == ["auto1", "auto3"]
    for step in range(3, 7):
        _run_step(schedule, args, step, micro_batches=4, finite=False)
    with pytest.raises(RuntimeError, match="non-finite on every row for 5 steps"):
        _run_step(schedule, args, 7, micro_batches=4, finite=False)


def _rows(seed: int, n: int = 3, length: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.randint(0, 128, (n, length), generator=torch.Generator().manual_seed(seed))
    return ids, torch.ones_like(ids)


def _trainer(tmp_path, **fhe_overrides) -> FHECircuitDistillationTrainer:
    """The real ``compute_loss`` and ``save_model`` on a bare trainer: a tiny Nemotron-H student, a copy of its teacher,
    running the coarse circuit calibrated on random rows."""
    teacher = _stock_nemotron_h(DT_BIAS).eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    fhe_args = _fhe_args(**{"fhe_calibrate": COARSE_P1, **fhe_overrides})
    trainer = object.__new__(FHECircuitDistillationTrainer)
    trainer.model = student
    trainer.teacher_model = teacher
    loss_knobs = {f.name: f.default for f in dataclasses.fields(TeacherDistillationConfig)
                  if f.name in ("distill_loss", "apply_hard_labels", "distill_jsd_beta", "distill_topk",
                                "distill_alpha", "distill_temperature", "use_chunked_distillation_loss")}
    trainer.args = types.SimpleNamespace(**loss_knobs, output_dir=str(tmp_path))
    trainer.distillation_loss_fn = teacher_distillation.require_distill_loss(trainer.args)
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda model: model)
    trainer._warned_empty_labels = True
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.stored = {}
    trainer.store_metrics = lambda metrics, train_eval="train", rows=1: trainer.stored.update(metrics)
    trainer.circuit = Circuit(student, tmp_path, spec=fhe_args.spec, rows=_rows(11))
    trainer.fhe_schedule = FHECircuitSchedule(trainer.circuit, fhe_args)
    trainer.fhe_schedule.on_train_begin(trainer.args, types.SimpleNamespace(max_steps=4, global_step=0), None)
    trainer.fhe_schedule.on_step_begin(trainer.args, types.SimpleNamespace(global_step=0), None)
    trainer.fhe_loss_weights = fhe_args.loss_weights
    trainer.fhe_anchor_weight = fhe_args.fhe_anchor_weight
    student.train()
    return trainer


def _batch() -> dict[str, torch.Tensor]:
    ids, mask = _rows(5, n=1, length=20)
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.clone()}


def _circuit_loss(trainer, weights: FHELossWeights) -> torch.Tensor:
    """The loss of a fresh step's first micro-batch, a circuit one, under ``weights``."""
    trainer.fhe_loss_weights = weights
    trainer.fhe_schedule._micro = 0
    return trainer.compute_loss(trainer.model, _batch())


def test_a_circuit_micro_batch_adds_each_weighted_circuit_loss_to_the_kl(tmp_path):
    trainer = _trainer(tmp_path)
    kl = _circuit_loss(trainer, FHELossWeights(0.0, 0.0, 0.0))
    assert torch.isfinite(kl) and kl > 1e-5
    assert torch.allclose(kl, torch.as_tensor(trainer.stored["kl"]))
    assert torch.allclose(kl, torch.as_tensor(trainer.stored["distillation_loss"]))

    var = _circuit_loss(trainer, FHELossWeights(1.0, 0.0, 0.0)) - kl
    assert var > 0 and torch.allclose(var, torch.as_tensor(trainer.stored["var_loss"]), rtol=1e-4)
    full = _circuit_loss(trainer, FHELossWeights(0.2, 0.02, 0.1))
    expected = kl + 0.2 * trainer.stored["var_loss"] + 0.02 * trainer.stored["range_loss"] + 0.1 * trainer.stored["stab_loss"]
    assert torch.allclose(full, torch.as_tensor(expected), rtol=1e-5)
    assert trainer.stored["alpha"] == 1.0 and trainer.stored["nonfinite_rows"] == 0.0

    # L_var alone trains the student's weights.
    trainer.model.zero_grad(set_to_none=True)
    (_circuit_loss(trainer, FHELossWeights(1.0, 0.0, 0.0)) - _circuit_loss(trainer, FHELossWeights(0.0, 0.0, 0.0))).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.model.parameters())


def test_an_anchor_micro_batch_runs_stock_ops_at_its_weight(tmp_path):
    trainer = _trainer(tmp_path, fhe_anchor_weight=3.0)
    circuit = trainer.compute_loss(trainer.model, _batch())
    anchor = trainer.compute_loss(trainer.model, _batch())
    # The student is a copy of its teacher, so stock ops match it and only the circuit moves the logits.
    assert trainer.stored["kl_plain"] < 1e-8 and trainer.stored["kl"] > 1e-5
    assert torch.allclose(anchor, 3.0 * torch.as_tensor(trainer.stored["kl_plain"]))
    assert circuit > anchor


def test_a_nonfinite_circuit_row_adds_no_gradient(tmp_path):
    trainer = _trainer(tmp_path)
    with torch.no_grad():
        trainer.circuit.ctrl._final_norm_wrapper.cheb_coeffs.fill_(float("nan"))
    loss = trainer.compute_loss(trainer.model, _batch())
    loss.backward()
    assert loss.item() == 0.0 and trainer.stored["nonfinite_rows"] == 1.0
    assert all(p.grad is None for p in trainer.model.parameters())
    assert trainer.fhe_schedule._nonfinite_rows == 1


def test_a_save_writes_stock_weights_and_the_circuit_then_trains_on_the_same_circuit(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    student = trainer.model
    ids = _batch()["input_ids"]
    trainer.circuit.set_alpha(1.0)
    with torch.no_grad():
        before = student(input_ids=ids).logits
    seen = {}

    def stock_save(self, output_dir=None, _internal_call=False):
        seen["mixer"] = type(self.model.model.layers[0].mixer)
        seen["keys"] = set(self.model.state_dict())

    monkeypatch.setattr(DistributedTeacherDistillationTrainer, "save_model", stock_save)
    params = {id(p) for p in student.parameters()}
    trainer.save_model(str(tmp_path / "checkpoint-1"))

    assert seen["mixer"] is NemotronHMamba2Mixer
    assert seen["keys"] == set(_stock_nemotron_h(DT_BIAS).state_dict())
    saved = FHECircuitConfig.load(tmp_path / "checkpoint-1" / "fhe_circuit_config.json")
    assert saved.poly_alpha == 1.0
    assert trainer.circuit.ctrl.is_active and {id(p) for p in student.parameters()} == params
    with torch.no_grad():
        assert torch.equal(student(input_ids=ids).logits, before)
