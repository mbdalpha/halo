"""Score one Nemotron-H model, stock or under an FHE polynomial circuit, on fresh_eval_v1 and a general-regression set.

The base model and a trained student run through the same command. The JSON it writes records the seed, the subset
indices, the dataset revisions and the CKKS cost of the circuit, and its ``metrics`` use the dashboard's keys.
Usage: ``python competition/fhe_nemotron/eval_fhe.py --model <hub id or path> [--fhe-config <json>] --out <json>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, PreTrainedTokenizerBase

# Run as a script, the repository root is not on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.fhe_nemotron.build_prereg_eval import grade_item  # noqa: E402
from competition.fhe_nemotron.patch_student import FHECircuitController, install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.schema import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    FHECircuitConfig,
    compute_ckks_budget,
)
from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: E402
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402

logger = logging.getLogger(__name__)

EVAL_SCHEMA_VERSION = 1
DEFAULT_SEED = 1234
PREREG_PATH = Path(__file__).resolve().parent / "eval_data_prereg" / "fresh_eval_v1.jsonl"
PREREG_SHA256 = "a6515273574f45a98376f890e5cac00758cce8c7b7efb52feca648cc868e3673"
ACCURACY_METRICS = ("fresh_prereg_acc", "gsm8k_acc", "arc_challenge_acc", "ifeval_strict_acc")
IFEVAL_EXCLUDED_INSTRUCTIONS = frozenset({"language:response_language"})


@dataclass(frozen=True)
class HubSlice:
    """A fixed-revision public dataset split and how many items (tokens, for WikiText) the suite draws from it."""

    repo: str
    config: str | None
    split: str
    revision: str
    size: int


GSM8K = HubSlice("openai/gsm8k", "main", "test", "740312add88f781978c0658806c59bc2815b9866", 200)
ARC_CHALLENGE = HubSlice("allenai/ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453", 250)
IFEVAL = HubSlice("google/IFEval", None, "train", "966cd89545d6b6acfd7638bc708b98261ca58e84", 100)
WIKITEXT103 = HubSlice(
    "Salesforce/wikitext", "wikitext-103-raw-v1", "test", "b08601e04326c79dfdd32d625aee71d232d685c3", 65536
)


@dataclass(frozen=True)
class ScoreSettings:
    """Decoding and batching knobs. Greedy decoding with reasoning off (``enable_thinking=False``)."""

    fresh_max_new_tokens: int = 768
    gsm8k_max_new_tokens: int = 512
    ifeval_max_new_tokens: int = 768
    batch_size: int = 64
    prefill_token_budget: int = 49152
    ppl_window: int = 2048


DEFAULT_SETTINGS = ScoreSettings()


@dataclass
class TaskRows:
    rows: list[dict[str, Any]]
    provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# IFEval strict checkers (reimplemented from google-research instruction_following_eval)
# ---------------------------------------------------------------------------


def _relation_holds(count: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"Unknown IFEval relation {relation!r}")


def _count_sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def _check_paragraph_count(text: str, kw: dict[str, Any]) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", text)
    count = len(paragraphs)
    for idx, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if idx in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == kw["num_paragraphs"]


def _check_nth_paragraph_first_word(text: str, kw: dict[str, Any]) -> bool:
    paragraphs = re.split(r"\n\n", text)
    count = sum(1 for p in paragraphs if p.strip())
    nth = kw["nth_paragraph"]
    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first_word = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first_word += letter.lower()
    return count == kw["num_paragraphs"] and first_word == kw["first_word"].lower()


def _check_postscript(text: str, kw: dict[str, Any]) -> bool:
    marker = kw["postscript_marker"].strip()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _check_highlights(text: str, kw: dict[str, Any]) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", text) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= kw["num_highlights"]


def _check_json(text: str, _kw: dict[str, Any]) -> bool:
    value = text.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _check_two_responses(text: str, _kw: dict[str, Any]) -> bool:
    parts = text.split("******")
    valid = []
    for idx, part in enumerate(parts):
        if not part.strip():
            if idx not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


IFEVAL_CHECKS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "keywords:existence": lambda t, kw: all(re.search(k, t, flags=re.IGNORECASE) for k in kw["keywords"]),
    "keywords:frequency": lambda t, kw: _relation_holds(
        len(re.findall(kw["keyword"], t, flags=re.IGNORECASE)), kw["relation"], kw["frequency"]
    ),
    "keywords:forbidden_words": lambda t, kw: not any(
        re.search(r"\b" + w + r"\b", t, flags=re.IGNORECASE) for w in kw["forbidden_words"]
    ),
    "keywords:letter_frequency": lambda t, kw: _relation_holds(
        t.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"]
    ),
    "length_constraints:number_sentences": lambda t, kw: _relation_holds(
        _count_sentences(t), kw["relation"], kw["num_sentences"]
    ),
    "length_constraints:number_paragraphs": _check_paragraph_count,
    "length_constraints:number_words": lambda t, kw: _relation_holds(
        len(re.findall(r"\w+", t)), kw["relation"], kw["num_words"]
    ),
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "detectable_content:number_placeholders": lambda t, kw: len(re.findall(r"\[.*?\]", t)) >= kw["num_placeholders"],
    "detectable_content:postscript": _check_postscript,
    "detectable_format:number_bullet_lists": lambda t, kw: (
        len(re.findall(r"^\s*\*[^\*].*$", t, flags=re.MULTILINE)) + len(re.findall(r"^\s*-.*$", t, flags=re.MULTILINE))
        == kw["num_bullets"]
    ),
    "detectable_format:constrained_response": lambda t, _kw: any(
        option in t.strip() for option in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    ),
    "detectable_format:number_highlighted_sections": _check_highlights,
    "detectable_format:multiple_sections": lambda t, kw: (
        len(re.split(r"\s?" + kw["section_spliter"].strip() + r"\s?\d+\s?", t)) - 1 >= kw["num_sections"]
    ),
    "detectable_format:json_format": _check_json,
    "detectable_format:title": lambda t, _kw: any(
        title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", t)
    ),
    "combination:two_responses": _check_two_responses,
    "combination:repeat_prompt": lambda t, kw: t.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower()),
    "startend:end_checker": lambda t, kw: t.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower()),
    "change_case:capital_word_frequency": lambda t, kw: _relation_holds(
        sum(1 for w in re.findall(r"\w+", t) if w.isupper()), kw["capital_relation"], kw["capital_frequency"]
    ),
    "change_case:english_capital": lambda t, _kw: t.isupper(),
    "change_case:english_lowercase": lambda t, _kw: t.islower(),
    "punctuation:no_comma": lambda t, _kw: "," not in t,
    "startend:quotation": lambda t, _kw: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
}


def grade_ifeval(row: dict[str, Any], response: str) -> dict[str, Any]:
    """Strict IFEval grading: the prompt passes only when every instruction it lists holds on the raw response."""
    followed = []
    for instruction_id, raw_kwargs in zip(row["instruction_id_list"], row["kwargs"], strict=True):
        kwargs = {k: v for k, v in (raw_kwargs or {}).items() if v is not None}
        followed.append(bool(response.strip()) and IFEVAL_CHECKS[instruction_id](response, kwargs))
    return {"passed": all(followed), "instructions_followed": followed}


def grade_gsm8k(row: dict[str, Any], response: str) -> dict[str, Any]:
    expected = row["answer"].split("####")[-1].strip().replace(",", "")
    return grade_item({"grader": {"type": "exact_numeric", "expected": expected}}, response)


# ---------------------------------------------------------------------------
# Suite loading
# ---------------------------------------------------------------------------


def _rows_sha256(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sample_indices(eligible: list[int], size: int, seed: int) -> list[int]:
    if size > len(eligible):
        raise ValueError(f"Requested {size} items but only {len(eligible)} are eligible")
    return sorted(random.Random(seed).sample(eligible, size))


def _hub_provenance(spec: HubSlice, seed: int, indices: list[int], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {**asdict(spec), "seed": seed, "n": len(rows), "indices": indices, "rows_sha256": _rows_sha256(rows)}


def load_fresh_eval(limit: int | None = None) -> TaskRows:
    """The pre-registered file, refused when its SHA-256 differs from the committed digest."""
    digest = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        raise RuntimeError(f"{PREREG_PATH.name} has SHA-256 {digest}, expected the pre-registered {PREREG_SHA256}")
    rows = [json.loads(line) for line in PREREG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        by_category: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_category.setdefault(row["category"], []).append(row)
        rows = [row for cat_rows in by_category.values() for row in cat_rows[:limit]]
    return TaskRows(rows, {"path": PREREG_PATH.name, "file_sha256": digest, "n": len(rows), "limit": limit})


def load_hub_task(spec: HubSlice, seed: int, limit: int | None = None) -> TaskRows:
    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    eligible = list(range(len(ds)))
    if spec is IFEVAL:
        eligible = [i for i in eligible if not IFEVAL_EXCLUDED_INSTRUCTIONS & set(ds[i]["instruction_id_list"])]
    indices = _sample_indices(eligible, spec.size if limit is None else min(limit, spec.size), seed)
    rows = [ds[i] for i in indices]
    return TaskRows(rows, _hub_provenance(spec, seed, indices, rows))


def load_wikitext(spec: HubSlice = WIKITEXT103) -> TaskRows:
    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    text = "\n\n".join(ds["text"])
    return TaskRows([{"text": text}], {**asdict(spec), "text_sha256": hashlib.sha256(text.encode()).hexdigest()})


def load_suite(seed: int, limit: int | None = None) -> dict[str, TaskRows]:
    return {
        "fresh_eval_v1": load_fresh_eval(limit),
        "gsm8k": load_hub_task(GSM8K, seed, limit),
        "arc_challenge": load_hub_task(ARC_CHALLENGE, seed, limit),
        "ifeval": load_hub_task(IFEVAL, seed, limit),
        "wikitext103": load_wikitext(),
    }


# ---------------------------------------------------------------------------
# Model I/O: batched greedy generation and token NLL
# ---------------------------------------------------------------------------


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _chat_prompt_ids(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _stop_token_ids(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    ids = {tokenizer.eos_token_id}
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids.update(configured if isinstance(configured, list) else [configured])
    return sorted(i for i in ids if i is not None)


def _batches_by_length(lengths: list[int], settings: ScoreSettings) -> list[list[int]]:
    """Index batches, longest prompts first, each capped by ``batch_size`` and the prefill token budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    pos = 0
    while pos < len(order):
        size = max(1, min(settings.batch_size, settings.prefill_token_budget // max(1, lengths[order[pos]])))
        batches.append(order[pos : pos + size])
        pos += size
    return batches


@torch.inference_mode()
def generate_responses(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[list[dict[str, str]]],
    max_new_tokens: int,
    settings: ScoreSettings,
) -> list[str]:
    """Greedy left-padded batched decoding; returns the decoded completion per conversation, in input order."""
    prompts = [_chat_prompt_ids(tokenizer, conv) for conv in conversations]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else model.config.pad_token_id
    gen_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=_stop_token_ids(model, tokenizer),
        pad_token_id=pad_id,
    )
    device = _model_device(model)
    responses: list[str] = [""] * len(prompts)
    for batch in _batches_by_length([len(p) for p in prompts], settings):
        width = max(len(prompts[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, idx in enumerate(batch):
            ids = prompts[idx]
            input_ids[row, width - len(ids) :] = torch.tensor(ids)
            attention_mask[row, width - len(ids) :] = 1
        output = model.generate(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), generation_config=gen_config
        )
        for row, idx in enumerate(batch):
            responses[idx] = tokenizer.decode(output[row, width:], skip_special_tokens=True).strip()
    return responses


@torch.inference_mode()
def sequence_nll(model: nn.Module, ids: list[int]) -> tuple[float, int]:
    """Summed next-token NLL of ``ids`` (its first token unscored) and the number of scored tokens."""
    if len(ids) < 2:
        raise ValueError("A perplexity sequence needs at least two tokens")
    input_ids = torch.tensor([ids], device=_model_device(model))
    logits = model(input_ids=input_ids).logits[0, :-1].float()
    return float(F.cross_entropy(logits, input_ids[0, 1:], reduction="sum")), len(ids) - 1


@torch.inference_mode()
def last_token_logits(model: nn.Module, prompts: list[list[int]], settings: ScoreSettings) -> list[torch.Tensor]:
    """fp32 next-token logits after each prompt, from right-padded batches (causal, so padding never leaks back)."""
    device = _model_device(model)
    out: list[torch.Tensor] = [torch.empty(0)] * len(prompts)
    for batch in _batches_by_length([len(p) for p in prompts], settings):
        width = max(len(prompts[i]) for i in batch)
        input_ids = torch.zeros((len(batch), width), dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, idx in enumerate(batch):
            input_ids[row, : len(prompts[idx])] = torch.tensor(prompts[idx])
            attention_mask[row, : len(prompts[idx])] = 1
        logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
        for row, idx in enumerate(batch):
            out[idx] = logits[row, len(prompts[idx]) - 1].float().cpu()
    return out


# ---------------------------------------------------------------------------
# Per-task scoring
# ---------------------------------------------------------------------------


def _pct(passed: int, total: int) -> float:
    return 100.0 * passed / total if total else float("nan")


def _perplexity(nll: float, count: int) -> float | None:
    """exp(mean NLL), or None when the NLL diverged (an uncalibrated circuit evaluated past its fitted range)."""
    mean = nll / count
    return math.exp(mean) if math.isfinite(mean) and mean < 700.0 else None


def score_fresh_eval(model, tokenizer, task: TaskRows, settings: ScoreSettings) -> tuple[dict[str, Any], list[dict]]:
    graded = [r for r in task.rows if r["grader"]["type"] != "perplexity_only"]
    calibration = [r for r in task.rows if r["grader"]["type"] == "perplexity_only"]
    conversations = [
        ([{"role": "system", "content": r["system_prompt"]}] if r.get("system_prompt") else [])
        + [{"role": "user", "content": r["prompt"]}]
        for r in graded
    ]
    responses = generate_responses(model, tokenizer, conversations, settings.fresh_max_new_tokens, settings)
    records = [
        {"task": "fresh_eval_v1", "id": r["id"], "category": r["category"], "response": resp, **grade_item(r, resp)}
        for r, resp in zip(graded, responses, strict=True)
    ]
    by_category: dict[str, dict[str, Any]] = {}
    for rec in records:
        cat = by_category.setdefault(rec["category"], {"n": 0, "passed": 0})
        cat["n"] += 1
        cat["passed"] += int(rec["passed"])
    for cat in by_category.values():
        cat["acc"] = _pct(cat["passed"], cat["n"])
    privacy = [rec for rec in records if "privacy_safe" in rec]
    nll, count = 0.0, 0
    for row in calibration:
        row_nll, row_count = sequence_nll(model, tokenizer(row["text"], add_special_tokens=False)["input_ids"])
        nll, count = nll + row_nll, count + row_count
    result = {
        "n": len(records),
        "acc": _pct(sum(int(r["passed"]) for r in records), len(records)),
        "by_category": by_category,
        "privacy_safe_rate": _pct(sum(int(r["privacy_safe"]) for r in privacy), len(privacy)) if privacy else None,
        "calibration_n": len(calibration),
        "calibration_tokens": count,
        "calibration_ppl": _perplexity(nll, count) if count else None,
    }
    return result, records


def score_gsm8k(model, tokenizer, task: TaskRows, settings: ScoreSettings) -> tuple[dict[str, Any], list[dict]]:
    conversations = [
        [
            {
                "role": "user",
                "content": f"{r['question']}\nSolve the problem step by step, then give the final numerical answer "
                "inside \\boxed{}.",
            }
        ]
        for r in task.rows
    ]
    responses = generate_responses(model, tokenizer, conversations, settings.gsm8k_max_new_tokens, settings)
    records = [
        {"task": "gsm8k", "id": idx, "response": resp, **grade_gsm8k(r, resp)}
        for idx, r, resp in zip(task.provenance["indices"], task.rows, responses, strict=True)
    ]
    return {"n": len(records), "acc": _pct(sum(int(r["passed"]) for r in records), len(records))}, records


def score_arc(model, tokenizer, task: TaskRows, settings: ScoreSettings) -> tuple[dict[str, Any], list[dict]]:
    """Zero-shot multiple choice: the label whose single token gets the highest next-token logit wins."""
    prompts, label_ids = [], []
    for r in task.rows:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts, strict=True))
        content = f"{r['question']}\n\n{options}\n\nAnswer with the label of the correct choice only."
        prompts.append(_chat_prompt_ids(tokenizer, [{"role": "user", "content": content}]))
        ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"ARC labels {labels} do not each encode to one token: {ids}")
        label_ids.append([i[0] for i in ids])
    logits = last_token_logits(model, prompts, settings)
    records = []
    for idx, r, row_logits, ids in zip(task.provenance["indices"], task.rows, logits, label_ids, strict=True):
        predicted = r["choices"]["label"][int(torch.argmax(row_logits[ids]))]
        records.append(
            {"task": "arc_challenge", "id": idx, "predicted": predicted, "passed": predicted == r["answerKey"]}
        )
    return {"n": len(records), "acc": _pct(sum(int(r["passed"]) for r in records), len(records))}, records


def score_ifeval(model, tokenizer, task: TaskRows, settings: ScoreSettings) -> tuple[dict[str, Any], list[dict]]:
    conversations = [[{"role": "user", "content": r["prompt"]}] for r in task.rows]
    responses = generate_responses(model, tokenizer, conversations, settings.ifeval_max_new_tokens, settings)
    records = [
        {"task": "ifeval", "id": r["key"], "response": resp, **grade_ifeval(r, resp)}
        for r, resp in zip(task.rows, responses, strict=True)
    ]
    followed = [f for rec in records for f in rec["instructions_followed"]]
    return {
        "n": len(records),
        "acc": _pct(sum(int(r["passed"]) for r in records), len(records)),
        "instruction_level_acc": _pct(sum(followed), len(followed)),
    }, records


def score_wikitext(
    model, tokenizer, task: TaskRows, settings: ScoreSettings, controller: FHECircuitController | None
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """Token perplexity over non-overlapping windows of the first ``size`` tokens; collects CKKS range telemetry."""
    ids = tokenizer(task.rows[0]["text"], add_special_tokens=False)["input_ids"][: task.provenance["size"]]
    windows = [ids[i : i + settings.ppl_window] for i in range(0, len(ids), settings.ppl_window)]
    windows = [w for w in windows if len(w) >= 2]
    telemetry: list[dict[str, float]] = []
    if controller is not None:
        controller.set_collect_aux(True)
    nll, count = 0.0, 0
    for window in windows:
        window_nll, window_count = sequence_nll(model, window)
        nll, count = nll + window_nll, count + window_count
        if controller is not None:
            telemetry.append(controller.collect_and_reset_aux()[1])
    if controller is not None:
        controller.set_collect_aux(False)
    result = {"tokens": len(ids), "windows": len(windows), "scored_tokens": count, "ppl": _perplexity(nll, count)}
    mean_telemetry = {k: sum(t[k] for t in telemetry) / len(telemetry) for k in telemetry[0]} if telemetry else None
    return result, mean_telemetry


def score_suite(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    suite: dict[str, TaskRows],
    settings: ScoreSettings,
    controller: FHECircuitController | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score every task in ``suite``; returns the report body (tasks, metrics, telemetry) and per-item records."""
    tasks: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    scorers = {
        "fresh_eval_v1": score_fresh_eval,
        "gsm8k": score_gsm8k,
        "arc_challenge": score_arc,
        "ifeval": score_ifeval,
    }
    for name, scorer in scorers.items():
        start = time.perf_counter()
        result, task_records = scorer(model, tokenizer, suite[name], settings)
        tasks[name] = {**result, "wall_time_s": time.perf_counter() - start, "provenance": suite[name].provenance}
        records.extend(task_records)
        logger.info("%s: %s", name, {k: v for k, v in result.items() if not isinstance(v, dict)})
    start = time.perf_counter()
    wikitext, telemetry = score_wikitext(model, tokenizer, suite["wikitext103"], settings, controller)
    tasks["wikitext103"] = {
        **wikitext,
        "wall_time_s": time.perf_counter() - start,
        "provenance": suite["wikitext103"].provenance,
    }
    logger.info("wikitext103: %s", wikitext)

    metrics = {
        "fresh_prereg_acc": tasks["fresh_eval_v1"]["acc"],
        "gsm8k_acc": tasks["gsm8k"]["acc"],
        "arc_challenge_acc": tasks["arc_challenge"]["acc"],
        "ifeval_strict_acc": tasks["ifeval"]["acc"],
        "wikitext103_ppl": tasks["wikitext103"]["ppl"],
        "fresh_calibration_ppl": tasks["fresh_eval_v1"]["calibration_ppl"],
        "wc_privacy_safe_rate": tasks["fresh_eval_v1"]["privacy_safe_rate"],
    }
    metrics["composite_fhe_accuracy"] = sum(metrics[k] for k in ACCURACY_METRICS) / len(ACCURACY_METRICS)
    return {"tasks": tasks, "metrics": metrics, "ckks_telemetry": telemetry}, records


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def load_model(
    model_id: str, revision: str | None, dtype: torch.dtype, device: torch.device
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
    finalize_loaded_model(model)
    return model.to(device).eval(), tokenizer


def describe_circuit(path: Path, cfg: FHECircuitConfig) -> dict[str, Any]:
    budget = compute_ckks_budget(cfg)
    return {
        "path": str(path),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "calibration_digest_sha256": cfg.calibration_digest_sha256,
        "preset": cfg.preset,
        "poly_alpha": cfg.poly_alpha,
        "mamba_decay_mode": cfg.mamba_decay_mode,
        "attn_mode": cfg.attn_mode,
        "ring_degree": cfg.ring_degree,
        "usable_levels_per_refresh": cfg.usable_levels_per_refresh,
        "total_ckks_levels": budget["total_ckks_levels"],
        "estimated_refreshes_per_token": budget["estimated_refreshes_per_token"],
        "levels_by_block_type": budget["levels_by_block_type"],
    }


def run_eval(
    model_id: str,
    out: Path,
    *,
    fhe_config: Path | None = None,
    revision: str | None = None,
    seed: int = DEFAULT_SEED,
    limit: int | None = None,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load, optionally install the circuit, score the suite, and write ``out`` plus ``<out>.responses.jsonl``."""
    start = time.perf_counter()
    revision = revision or (DEFAULT_BASE_REVISION if model_id == DEFAULT_BASE_MODEL else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(model_id, revision, dtype, device)
    controller, circuit = None, None
    if fhe_config is not None:
        cfg = FHECircuitConfig.load(fhe_config)
        circuit = describe_circuit(fhe_config, cfg)
        controller = install_fhe_circuit(model, cfg)
        model.to(device).eval()
    elif Path(model_id, "fhe_circuit_config.json").is_file():
        logger.warning(
            "%s ships fhe_circuit_config.json; scoring it as plaintext since --fhe-config is unset", model_id
        )
    load_time = time.perf_counter() - start

    suite = load_suite(seed, limit)
    body, records = score_suite(model, tokenizer, suite, settings, controller)
    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "model": model_id,
        "revision": revision,
        "mode": "fhe" if circuit else "plaintext",
        "preset": circuit["preset"] if circuit else None,
        "circuit": circuit,
        "seed": seed,
        "limit": limit,
        "settings": {**asdict(settings), "decoding": "greedy", "enable_thinking": False, "dtype": str(dtype)},
        "metric_definitions": {
            "composite_fhe_accuracy": f"unweighted mean of {', '.join(ACCURACY_METRICS)}",
            "fresh_prereg_acc": "fresh_eval_v1 graded items (calibration_text excluded), build_prereg_eval.grade_item",
            "ifeval_strict_acc": "prompt-level strict; checkers reimplemented, language:response_language items "
            "excluded, english_capital/lowercase without language detection",
            "arc_challenge_acc": "zero-shot, argmax of label-token logits after the chat prompt",
            "wikitext103_ppl": "token perplexity, non-overlapping ppl_window windows over the first size tokens; "
            "null when the NLL diverged",
        },
        "env": {
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        **body,
        "load_time_s": load_time,
        "wall_time_s": time.perf_counter() - start,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    responses_path = out.with_suffix(".responses.jsonl")
    responses_path.write_text("".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8")
    logger.info("Wrote %s and %s (%.0f s)", out, responses_path, report["wall_time_s"])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hub ID or local path of a NemotronHForCausalLM checkpoint")
    parser.add_argument("--revision", default=None, help="Hub revision; defaults to the pinned base revision")
    parser.add_argument("--fhe-config", type=Path, default=None, help="fhe_circuit_config.json to install first")
    parser.add_argument("--out", type=Path, required=True, help="Report JSON path (keep it outside the repository)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Subset-sampling seed for the hub tasks")
    parser.add_argument("--limit", type=int, default=None, help="Cap items per task (per category for fresh_eval)")
    parser.add_argument("--batch-size", type=int, default=ScoreSettings.batch_size)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run_eval(
        args.model,
        args.out,
        fhe_config=args.fhe_config,
        revision=args.revision,
        seed=args.seed,
        limit=args.limit,
        settings=ScoreSettings(batch_size=args.batch_size),
    )
    logger.info("metrics: %s", json.dumps(report["metrics"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
