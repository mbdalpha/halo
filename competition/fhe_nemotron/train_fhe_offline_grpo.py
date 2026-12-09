#!/usr/bin/env python3
"""Stage-2 White Circle Offline GRPO trainer for FHE-adapted NVIDIA-Nemotron-3-Nano-4B-BF16.

Thin wrapper around Halo 1.3.1's `scripts/training/grpo/offline.py` and `OfflineGRPOTrainer` that:
1. Loads the Stage-1 FHE checkpoint + `fhe_circuit_config.json` and installs the polynomial FHE
   circuit on the policy model instance (`install_fhe_circuit(model, fhe_cfg)`) at strict alpha=1.0
   (NEVER monkey-patching model classes globally — Anti-Bug Invariant #1).
2. Adds a gentle Bel-0 variance-range anchor (`fhe_var_weight = 0.02`, plus range & stability
   anchors) to Offline GRPO's DAPO loss so Stage-2 RL never drifts layer variances or activations
   out of 128-bit CKKS polynomial bounds, with exact `gradient_accumulation_steps` normalization
   under `OfflineGRPOTrainer.LOSS_IS_OWN_MEAN = True` and runtime `requires_grad` verification
   (Anti-Bug Invariant #2).
3. Exports clean stock-key `NemotronHForCausalLM` safetensors alongside `fhe_circuit_config.json`
   on every save and at run end.
"""

from __future__ import annotations

import json
import logging
import shutil
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.config_validation import ValidatedConfig, reject_unsupported_args, require_finite
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, warn_if_reply_misses_generation_prompt
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import alias_images_column, render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns, reject_preprocessed_pixel_columns
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_export_processor,
    load_model_and_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.offline.offline_rules import (
    reject_offline_vlm_parallelism,
    reject_unsupported_reference_input,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

logger = logging.getLogger(__name__)

_FORBIDDEN_WRAPPER_KEY_FRAGMENTS = (
    ".orig_mixer.",
    ".orig_norm.",
    ".orig_attn.",
    ".wrapped.",
    "._orig_mod.",
)


@dataclass
class FHEOfflineGRPOArguments(ValidatedConfig):
    """FHE polynomial circuit and CKKS variance-range anchor arguments for Stage-2 Offline GRPO."""

    fhe_config_path: str | None = field(
        default=None,
        metadata={
            "help": "Path to fhe_circuit_config.json. When unset, defaults to "
            "<model_name_or_path>/fhe_circuit_config.json (local or HuggingFace Hub)."
        },
    )
    fhe_alpha: float = field(
        default=1.0,
        metadata={
            "help": "Polynomial homotopy blend alpha in [0, 1]; Stage-2 RL stays strictly at 1.0."
        },
    )
    fhe_var_weight: float = field(
        default=0.02,
        metadata={
            "help": "Bel-0 RMSNorm variance-range anchor weight during Stage-2 Offline GRPO "
            "(prevents RL from drifting layer variances out of CKKS polynomial bounds)."
        },
    )
    fhe_range_weight: float = field(
        default=0.01,
        metadata={
            "help": "Activation & attention logit range hinge anchor weight during Stage-2 Offline GRPO."
        },
    )
    fhe_stab_weight: float = field(
        default=0.05,
        metadata={
            "help": "Mamba-2 polynomial decay stability anchor weight during Stage-2 Offline GRPO."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, ge=0.0, le=1.0, fhe_alpha=self.fhe_alpha)
        require_finite(
            owner,
            ge=0.0,
            fhe_var_weight=self.fhe_var_weight,
            fhe_range_weight=self.fhe_range_weight,
            fhe_stab_weight=self.fhe_stab_weight,
        )


def resolve_fhe_config_path(model_name_or_path: str, explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"fhe_config_path does not exist: {path}")
        return path
    local_path = Path(model_name_or_path) / "fhe_circuit_config.json"
    if local_path.is_file():
        return local_path
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        return Path(hf_hub_download(repo_id=model_name_or_path, filename="fhe_circuit_config.json"))
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not find fhe_circuit_config.json in {model_name_or_path!r}; pass --fhe_config_path=... explicitly."
        ) from exc


def load_fhe_config(config_path: Path) -> Any:
    """Load FHECircuitConfig cleanly using WS1's competition.fhe_nemotron.schema module."""
    from competition.fhe_nemotron import schema as fhe_schema  # noqa: PLC0415

    cfg_cls = getattr(fhe_schema, "FHECircuitConfig", None)
    if cfg_cls is not None:
        for loader_name in ("load", "from_json", "from_file", "from_json_file"):
            loader = getattr(cfg_cls, loader_name, None)
            if callable(loader):
                return loader(str(config_path))
        if hasattr(cfg_cls, "from_dict"):
            return cfg_cls.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
    for fn_name in ("load_fhe_circuit_config", "load_fhe_config"):
        fn = getattr(fhe_schema, fn_name, None)
        if callable(fn):
            return fn(str(config_path))
    raise ImportError("Unable to load FHECircuitConfig from competition.fhe_nemotron.schema")


def save_fhe_config_artifact(fhe_cfg: Any, source_path: Path | None, output_dir: Path, alpha: float) -> Path:
    """Write fhe_circuit_config.json into output_dir with poly_alpha pinned to `alpha`."""
    dest = output_dir / "fhe_circuit_config.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    for saver_name in ("save", "to_json", "to_json_file"):
        saver = getattr(fhe_cfg, saver_name, None)
        if callable(saver):
            try:
                if hasattr(fhe_cfg, "poly_alpha"):
                    fhe_cfg.poly_alpha = float(alpha)
                saver(str(dest))
                if dest.is_file():
                    return dest
            except TypeError:
                pass
    if source_path is not None and source_path.is_file():
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        payload["poly_alpha"] = float(alpha)
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dest
    raise RuntimeError(f"Could not serialize fhe_circuit_config.json to {dest}")


def verify_exported_stock_keys(output_dir: Path) -> None:
    """Verify exported safetensors contain clean stock NemotronHForCausalLM keys (no wrapper prefix leaks)."""
    index_file = output_dir / "model.safetensors.index.json"
    single_file = output_dir / "model.safetensors"
    keys: list[str] = []
    if index_file.is_file():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        keys = list((data.get("weight_map") or {}).keys())
    elif single_file.is_file():
        try:
            from safetensors import safe_open  # noqa: PLC0415

            with safe_open(str(single_file), framework="pt", device="cpu") as fh:
                keys = list(fh.keys())
        except ImportError:
            return
    if not keys:
        return
    leaked = [k for k in keys if any(frag in k for frag in _FORBIDDEN_WRAPPER_KEY_FRAGMENTS)]
    if leaked:
        raise RuntimeError(
            f"Exported checkpoint in {output_dir} leaked FHE wrapper keys ({len(leaked)} keys, e.g. {leaked[:5]}). "
            "Check WS1 patch_student attribute naming or unwrap_fhe_circuit."
        )


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
    is_vlm: bool,
):
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


class FHEOfflineGRPOTrainer(OfflineGRPOTrainer):
    """OfflineGRPOTrainer with active alpha=1.0 FHE circuit + CKKS variance-range anchor."""

    def __init__(
        self,
        *args,
        fhe_controller: Any = None,
        fhe_cfg: Any = None,
        fhe_cfg_source_path: Path | None = None,
        fhe_alpha: float = 1.0,
        fhe_var_weight: float = 0.02,
        fhe_range_weight: float = 0.01,
        fhe_stab_weight: float = 0.05,
        **kwargs,
    ):
        self.fhe_controller = fhe_controller
        self.fhe_cfg = fhe_cfg
        self.fhe_cfg_source_path = fhe_cfg_source_path
        self.fhe_alpha = float(fhe_alpha)
        self.fhe_var_weight = float(fhe_var_weight)
        self.fhe_range_weight = float(fhe_range_weight)
        self.fhe_stab_weight = float(fhe_stab_weight)
        self._fhe_metrics_buf: dict[str, dict[str, list[float]]] = {
            "train": defaultdict(list),
            "eval": defaultdict(list),
        }
        # Ensure aux collection is strictly OFF during OfflineGRPOTrainer.__init__'s run-start KL reference sweep.
        if self.fhe_controller is not None:
            self.fhe_controller.set_alpha(self.fhe_alpha)
            self.fhe_controller.set_collect_aux(False)
        super().__init__(*args, **kwargs)

    def _has_aux_anchor(self) -> bool:
        return (
            self.fhe_var_weight > 0.0
            or self.fhe_range_weight > 0.0
            or self.fhe_stab_weight > 0.0
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        collect_aux = self.fhe_controller is not None and self._has_aux_anchor()
        if self.fhe_controller is not None:
            self.fhe_controller.set_alpha(self.fhe_alpha)
            self.fhe_controller.set_collect_aux(collect_aux)

        try:
            grpo_loss = super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            if self.fhe_controller is not None:
                aux_losses, telemetry = self.fhe_controller.collect_and_reset_aux()
            else:
                aux_losses, telemetry = {}, {}
        finally:
            if self.fhe_controller is not None:
                self.fhe_controller.set_collect_aux(False)

        mode = "train" if model.training else "eval"
        buf = self._fhe_metrics_buf[mode]
        buf["fhe/alpha"].append(self.fhe_alpha)
        buf["fhe/grpo_loss"].append(float(grpo_loss.detach().float().item()))

        total_loss = grpo_loss
        if collect_aux and aux_losses:
            aux_weighted: torch.Tensor | None = None
            for aux_key, weight in (
                ("var_loss", self.fhe_var_weight),
                ("range_loss", self.fhe_range_weight),
                ("stab_loss", self.fhe_stab_weight),
            ):
                tensor = aux_losses.get(aux_key)
                if tensor is None:
                    continue
                buf[f"fhe/{aux_key}"].append(float(tensor.detach().float().item()))
                if weight <= 0.0:
                    continue
                if model.training and torch.is_grad_enabled() and not tensor.requires_grad:
                    raise RuntimeError(
                        f"FHE auxiliary loss '{aux_key}' has requires_grad=False during training! "
                        "This violates Anti-Bug Invariant #2 (usually caused by gradient_checkpointing: true "
                        "wrapping norm/activation modules). Set gradient_checkpointing: false."
                    )
                scaled_term = tensor.to(device=grpo_loss.device, dtype=grpo_loss.dtype) * weight
                aux_weighted = scaled_term if aux_weighted is None else aux_weighted + scaled_term

            if aux_weighted is not None:
                # OfflineGRPOTrainer sets LOSS_IS_OWN_MEAN=True (its DAPO loss already divides by the
                # optimizer step's grad_accum normalizer). Divide per-microbatch aux loss by
                # gradient_accumulation_steps during training so the effective anchor weight stays exact.
                grad_accum = max(1, int(self.args.gradient_accumulation_steps)) if model.training else 1
                total_loss = grpo_loss + (aux_weighted / grad_accum)
                buf["fhe/aux_loss_total"].append(float(aux_weighted.detach().float().item()))

        for tel_key, tel_val in (telemetry or {}).items():
            if isinstance(tel_val, (int, float)):
                buf[f"fhe/{tel_key}"].append(float(tel_val))
            elif torch.is_tensor(tel_val) and tel_val.numel() == 1:
                buf[f"fhe/{tel_key}"].append(float(tel_val.detach().float().item()))

        return total_loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        buf = self._fhe_metrics_buf[mode]
        prefix = "eval_" if mode == "eval" else ""
        extra = {f"{prefix}{k}": round(statistics.fmean(vals), 6) for k, vals in buf.items() if vals}
        buf.clear()
        super().log({**logs, **extra}, start_time)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        target_dir = Path(output_dir or self.args.output_dir)

        # If WS1's controller provides an explicit unwrap context manager or clean state_dict hook,
        # honor it; otherwise standard Halo save_model writes stock NemotronHForCausalLM keys directly
        # because WS1 preserves exact child attribute names (in_proj, conv1d, out_proj, norm, ...).
        unwrap_ctx = getattr(self.fhe_controller, "unwrapped_for_save", None)
        if callable(unwrap_ctx):
            with unwrap_ctx(self.model):
                super().save_model(output_dir=str(target_dir), _internal_call=_internal_call)
        else:
            super().save_model(output_dir=str(target_dir), _internal_call=_internal_call)

        if is_global_main_process():
            verify_exported_stock_keys(target_dir)
            if self.fhe_cfg is not None or self.fhe_cfg_source_path is not None:
                saved_cfg = save_fhe_config_artifact(
                    self.fhe_cfg, self.fhe_cfg_source_path, target_dir, alpha=self.fhe_alpha
                )
                logger.info(f"Saved FHE circuit config to {saved_cfg}")


def main() -> None:
    args, offline_grpo_config, model_config, dist_args, fhe_args = parse_script_args(
        OfflineGRPOScriptArguments,
        OfflineGRPOConfig,
        ModelArguments,
        ParallelismArguments,
        FHEOfflineGRPOArguments,
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="fhe-offline-grpo",
        trainer_cls=FHEOfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    if offline_grpo_config.gradient_checkpointing and (
        fhe_args.fhe_var_weight > 0.0 or fhe_args.fhe_range_weight > 0.0 or fhe_args.fhe_stab_weight > 0.0
    ):
        logger.warning(
            "gradient_checkpointing=True with active FHE auxiliary anchors (fhe_var_weight=%.4f). "
            "Prefer gradient_checkpointing=False (Anti-Bug Invariant #2) unless inner-only checkpointing "
            "preserves requires_grad=True on aux losses.",
            fhe_args.fhe_var_weight,
        )

    fhe_cfg_path = resolve_fhe_config_path(model_config.model_name_or_path, fhe_args.fhe_config_path)
    fhe_cfg = load_fhe_config(fhe_cfg_path)

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.conversation_field,
    )
    ds = alias_images_column(ds, args.images_field, str(args.dataset))
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="FHE Offline GRPO"
    )
    if is_vlm:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_preprocessed_pixel_columns(ds, "FHE Offline GRPO")
        reject_offline_vlm_parallelism(parallelism_config)
        reject_unsupported_args(
            "FHE Offline GRPO on image data",
            generate_eval_examples=args.generate_eval_examples,
            **template_column_kwargs(args),
        )
    else:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_image_columns(ds, "FHE Offline GRPO")

    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=FHEOfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    if is_vlm:
        policy = load_policy_model(
            context, offline_grpo_config, model_config, args, vlm_run=is_vlm, attn_default=requested_attn
        )
        model, tokenizer = policy.model, policy.tokenizer
    else:
        model, tokenizer = load_model_and_tokenizer(
            context, offline_grpo_config, model_config, args, attn_default=requested_attn
        )

    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer) if is_vlm else tokenizer

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)

    # Install FHE polynomial circuit on the policy instance ONLY (Anti-Bug Invariant #1).
    from competition.fhe_nemotron.patch_student import install_fhe_circuit  # noqa: PLC0415

    fhe_controller = install_fhe_circuit(model, fhe_cfg)
    fhe_controller.set_alpha(fhe_args.fhe_alpha)
    fhe_controller.set_collect_aux(False)

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
        is_vlm=is_vlm,
    )
    if ref_model is not None:
        ref_controller = install_fhe_circuit(ref_model, fhe_cfg)
        ref_controller.set_alpha(fhe_args.fhe_alpha)
        ref_controller.set_collect_aux(False)

    log_model_info(model, tokenizer)
    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    warn_if_reply_misses_generation_prompt(processing_class)

    ds_processed = (
        ds
        if is_vlm
        else coordinated_map(
            ds,
            partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
            desc="Applying chat templates",
            **map_kwargs,
        )
    )

    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
        multimodal_rows=is_vlm,
    )

    barrier()

    export_processor = None if is_vlm else load_export_processor(model_config, args, tokenizer)
    trainer = FHEOfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=is_vlm,
        fhe_controller=fhe_controller,
        fhe_cfg=fhe_cfg,
        fhe_cfg_source_path=fhe_cfg_path,
        fhe_alpha=fhe_args.fhe_alpha,
        fhe_var_weight=fhe_args.fhe_var_weight,
        fhe_range_weight=fhe_args.fhe_range_weight,
        fhe_stab_weight=fhe_args.fhe_stab_weight,
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="FHE Offline GRPO",
        extra_start_log=[
            f"modality: {'vlm' if is_vlm else 'text'}",
            f"fhe_config: {fhe_cfg_path}",
            f"fhe_alpha: {fhe_args.fhe_alpha}",
            f"fhe_anchors: var={fhe_args.fhe_var_weight}, range={fhe_args.fhe_range_weight}, stab={fhe_args.fhe_stab_weight}",
        ],
    )

    # Save final clean stock-key safetensors + fhe_circuit_config.json into output_dir.
    trainer.save_model(offline_grpo_config.output_dir)
    if is_global_main_process():
        tokenizer.save_pretrained(offline_grpo_config.output_dir)
        # Ensure original calibration provenance stays intact if output_dir != source_dir
        dest_cfg = Path(offline_grpo_config.output_dir) / "fhe_circuit_config.json"
        if not dest_cfg.is_file() and fhe_cfg_path.is_file():
            shutil.copy2(fhe_cfg_path, dest_cfg)


if __name__ == "__main__":
    with_distributed_teardown(main)()
