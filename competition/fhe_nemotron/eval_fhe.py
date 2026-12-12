"""The ft-nemotron eval command: score one Nemotron-H checkpoint with stock ops, under its CKKS polynomial circuit, or both.

Base and trained models run the same items: seeded slices of GSM8K, ARC-Challenge and IFEval, the pre-registered
fresh_eval_v1 set, seeded WikiText-103 windows and any ``--eval-file``. Decoding is greedy with reasoning off.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
import string
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    PreTrainedTokenizerBase,
)

# Run as a script, the repository root is not on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.fhe_nemotron.build_prereg_eval import grade_item  # noqa: E402
from competition.fhe_nemotron.patch_student import FHECircuitController, install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.schema import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    OP_FAMILIES,
    PRESETS,
    FHECircuitConfig,
    compute_ckks_budget,
)
from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: E402
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = 2
PREREG_PATH = Path(__file__).resolve().parent / "eval_data_prereg" / "fresh_eval_v1.jsonl"
PREREG_SHA256 = "a6515273574f45a98376f890e5cac00758cce8c7b7efb52feca648cc868e3673"
BASE_CIRCUIT_DIR = Path(__file__).resolve().parent / "results" / "gate"
MODES = ("plaintext", "fhe", "both")
KINDS = ("numeric", "choice", "short_answer", "ifeval", "fresh_eval_v1", "perplexity")
TASK_METRICS = {
    "gsm8k": "gsm8k_acc",
    "arc_challenge": "arc_challenge_acc",
    "ifeval": "ifeval_strict_acc",
    "fresh_eval_v1": "fresh_prereg_acc",
    "eval_file": "eval_file_acc",
}
COMPOSITE_TASKS = ("gsm8k", "arc_challenge", "ifeval", "fresh_eval_v1")
IFEVAL_UNGRADABLE = frozenset({"language:response_language"})

EVAL_FILE_HELP = """\
--eval-file accepts JSONL, one item per line. The kind is detected per row in this order, or forced with
"type": one of numeric, choice, short_answer, ifeval, fresh_eval_v1, perplexity. A row no rule matches stops the
run before any scoring.

  prompt      "messages" (chat list, last turn from the user), or the first of "prompt", "question", "input",
              "instruction", "problem"; optional "system" or "system_prompt". "id" is optional.
  fresh_eval_v1  a "grader" object with a "type" (the pre-registered schema); graded by build_prereg_eval.
  ifeval      "instruction_id_list" and "kwargs" (google/IFEval rows); strict prompt-level accuracy.
  choice      "choices" or "options": a list of strings, {"label": [...], "text": [...]}, or {"A": "...", ...};
              the answer in "answer", "answerKey", "label" or "target" as a letter, a 0-based index, one of the
              given labels, or the option text. Scored by the next-token logit of each option letter.
  numeric     an answer ("answer", "final_answer", "target", "expected") that parses as a number, GSM8K's
              "... #### 42" included; the model's \\boxed{} or last number must equal it.
  short_answer  any other answer string, or a list of accepted strings (also as "answers"); the model's
              \\boxed{}, "Answer:" line or final line must match one after lowercasing and dropping punctuation
              and articles ("match": "exact" compares stripped strings instead).
  perplexity  a "text" field and no answer; adds to the file's perplexity.
"""

METRIC_DEFINITIONS = {
    "composite_fhe_accuracy": f"unweighted mean of {', '.join(TASK_METRICS[t] for t in COMPOSITE_TASKS)} "
    "in this mode (the key keeps the dashboard's name; plaintext_check holds the stock-op value)",
    "gsm8k_acc": "seeded GSM8K test slice, \\boxed{} or last number equals the #### answer",
    "arc_challenge_acc": "seeded ARC-Challenge test slice, options relettered A..; argmax of the option letters' "
    "next-token logits ('A' or ' A') after the chat prompt",
    "ifeval_strict_acc": "seeded IFEval slice without language:response_language rows, prompt-level strict; "
    "english_capital/lowercase checked without language detection",
    "fresh_prereg_acc": "all graded fresh_eval_v1 items, build_prereg_eval.grade_item",
    "eval_file_acc": "every graded --eval-file row, graded per detected kind",
    "wikitext103_ppl": "token perplexity over seeded BOS-prefixed windows of the joined test split; null when a "
    "window's logits were not finite",
}
DEVIATIONS = [
    "wc_privacy_safe_rate dropped (the White Circle stage is cut).",
    "metrics holds the FHE-mode numbers and plaintext_check the stock-op numbers; each is null when its mode did "
    "not run. Both gain fresh_prereg_acc, composite_fhe_accuracy, ifeval_instruction_acc and fresh_calibration_ppl.",
    "The base model's circuit comes from the repository's calibrated base config, not a calibration pass inside "
    "this command.",
]


@dataclass(frozen=True)
class HubSlice:
    """A pinned public dataset split and how many items, or WikiText windows, the seed draws from it."""

    repo: str
    config: str | None
    split: str
    revision: str
    size: int


GSM8K = HubSlice("openai/gsm8k", "main", "test", "740312add88f781978c0658806c59bc2815b9866", 200)
ARC_CHALLENGE = HubSlice("allenai/ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453", 250)
IFEVAL = HubSlice("google/IFEval", None, "train", "966cd89545d6b6acfd7638bc708b98261ca58e84", 100)
WIKITEXT103 = HubSlice(
    "Salesforce/wikitext", "wikitext-103-raw-v1", "test", "b08601e04326c79dfdd32d625aee71d232d685c3", 64
)


@dataclass(frozen=True)
class ScoreSettings:
    """Decoding, batching and window knobs; ``max_new_tokens`` is per item kind."""

    max_new_tokens: dict[str, int] = field(
        default_factory=lambda: {"numeric": 512, "short_answer": 256, "ifeval": 768, "fresh_eval_v1": 768}
    )
    batch_size: int = 64
    prefill_token_budget: int = 49152
    # rows x prompt_len^2: the circuit's attention keeps about eight fp32 [rows, heads, T, T] tensors live in
    # prefill (scores, Clenshaw terms, weights); 2**23 holds each near 1.3 GiB on the 40-head model.
    attention_score_budget: int = 2**23
    ppl_window: int = 1024


@dataclass(frozen=True)
class EvalItem:
    """One scored unit: a chat prompt and its grader payload, or a token sequence for perplexity."""

    id: str
    kind: str
    group: str
    messages: list[dict[str, str]]
    target: dict[str, Any]


@dataclass
class Task:
    name: str
    items: list[EvalItem]
    provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# Graders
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


# google-research instruction_following_eval, strict mode, without its language detection.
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


def grade_ifeval(target: dict[str, Any], response: str) -> dict[str, Any]:
    """Strict IFEval: the prompt passes only when every listed instruction holds on the raw, non-empty response."""
    followed = [
        bool(response.strip()) and IFEVAL_CHECKS[instruction_id](response, kwargs)
        for instruction_id, kwargs in zip(target["instruction_id_list"], target["kwargs"], strict=True)
    ]
    return {"passed": all(followed), "instructions_followed": followed}


def _last_boxed(text: str) -> str | None:
    """Content of the last balanced ``\\boxed{...}``, or None."""
    found, pos = None, text.find("\\boxed{")
    while pos != -1:
        start = cur = pos + len("\\boxed{")
        depth = 1
        while cur < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[cur], 0)
            cur += 1
        if depth == 0:
            found = text[start : cur - 1]
        pos = text.find("\\boxed{", cur)
    return found


def _final_answer_text(response: str) -> str:
    boxed = _last_boxed(response)
    if boxed is not None:
        return boxed
    marked = re.findall(r"(?:final answer|answer)\s*(?:is)?\s*[:=]\s*(.+)", response, flags=re.IGNORECASE)
    if marked:
        return marked[-1]
    lines = [line for line in response.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _normalize_answer(text: str) -> str:
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text.lower())
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def grade_short_answer(target: dict[str, Any], response: str) -> dict[str, Any]:
    predicted = _final_answer_text(response)
    if target["match"] == "exact":
        passed = predicted.strip() in [a.strip() for a in target["answers"]]
    else:
        passed = _normalize_answer(predicted) in [_normalize_answer(a) for a in target["answers"]]
    return {"passed": passed, "extracted": predicted.strip()}


GENERATIVE_GRADERS: dict[str, Callable[[dict[str, Any], str], dict[str, Any]]] = {
    "numeric": lambda t, r: grade_item({"grader": {"type": "exact_numeric", "expected": t["expected"]}}, r),
    "short_answer": grade_short_answer,
    "ifeval": grade_ifeval,
    "fresh_eval_v1": lambda t, r: grade_item(t, r),
}


# ---------------------------------------------------------------------------
# Row parsing: every task, hub slices included, goes through parse_row
# ---------------------------------------------------------------------------

PROMPT_FIELDS = ("prompt", "question", "input", "instruction", "problem")
ANSWER_FIELDS = ("answer", "final_answer", "target", "expected", "answers")
CHOICE_ANSWER_FIELDS = ("answer", "answerKey", "label", "target")
NUMERIC_SUFFIX = "\n\nSolve the problem step by step, then give the final numerical answer inside \\boxed{}."
SHORT_SUFFIX = "\n\nGive the final answer inside \\boxed{}."
CHOICE_SUFFIX = "\n\nAnswer with the letter of the correct option only."


def _parse_number(value: Any) -> str | None:
    """The canonical decimal string of a numeric answer (GSM8K ``#### n`` included), or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    text = str(value).split("####")[-1].strip().replace(",", "").removeprefix("$")
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return str(number) if number.is_finite() else None


def _row_messages(row: dict[str, Any], where: str) -> list[dict[str, str]]:
    system = row.get("system") or row.get("system_prompt")
    if "messages" in row:
        messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        if not messages or messages[-1]["role"] != "user":
            raise ValueError(f"{where}: 'messages' must end with a user turn")
    else:
        prompt = next((row[f] for f in PROMPT_FIELDS if isinstance(row.get(f), str) and row[f].strip()), None)
        if prompt is None:
            raise ValueError(f"{where}: no prompt; give 'messages' or one of {PROMPT_FIELDS}")
        messages = [{"role": "user", "content": prompt}]
    return ([{"role": "system", "content": system}] if system else []) + messages


def _with_suffix(messages: list[dict[str, str]], suffix: str) -> list[dict[str, str]]:
    return [*messages[:-1], {"role": "user", "content": messages[-1]["content"] + suffix}]


def _choices(row: dict[str, Any], where: str) -> tuple[list[str], list[str]]:
    """``(labels, texts)`` of a multiple-choice row."""
    raw = row.get("choices", row.get("options"))
    if isinstance(raw, dict) and set(raw) == {"label", "text"}:
        labels, texts = [str(x) for x in raw["label"]], [str(x) for x in raw["text"]]
    elif isinstance(raw, dict):
        labels, texts = [str(k) for k in raw], [str(v) for v in raw.values()]
    elif isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        labels, texts = list(string.ascii_uppercase[: len(raw)]), list(raw)
    else:
        raise ValueError(f"{where}: 'choices' must be a list of strings, {{label, text}}, or a label->text map")
    if not 2 <= len(texts) <= 26 or len(labels) != len(texts):
        raise ValueError(f"{where}: need 2 to 26 options with one label each, got {len(texts)}")
    return labels, texts


def _choice_index(row: dict[str, Any], labels: list[str], texts: list[str], where: str) -> int:
    answer = next((row[f] for f in CHOICE_ANSWER_FIELDS if f in row), None)
    if isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < len(texts):
        return answer
    if isinstance(answer, str):
        key = answer.strip()
        for candidates in (labels, list(string.ascii_uppercase[: len(texts)])):
            if key in candidates:
                return candidates.index(key)
        normalized = [_normalize_answer(t) for t in texts]
        if _normalize_answer(key) in normalized:
            return normalized.index(_normalize_answer(key))
    raise ValueError(f"{where}: answer {answer!r} names none of the options {labels}")


def _detect_kind(row: dict[str, Any], where: str) -> str:
    if "type" in row:
        if row["type"] not in KINDS:
            raise ValueError(f"{where}: unknown type {row['type']!r}, expected one of {KINDS}")
        return row["type"]
    if isinstance(row.get("grader"), dict) and "type" in row["grader"]:
        return "fresh_eval_v1"
    if "instruction_id_list" in row:
        return "ifeval"
    if "choices" in row or "options" in row:
        return "choice"
    answer = next((row[f] for f in ANSWER_FIELDS if f in row), None)
    if answer is not None:
        return "numeric" if _parse_number(answer) is not None else "short_answer"
    if isinstance(row.get("text"), str):
        return "perplexity"
    raise ValueError(f"{where}: cannot tell how to grade a row with keys {sorted(row)}; see --help")


def parse_row(row: dict[str, Any], item_id: str, group: str | None = None) -> EvalItem:
    """Normalize one benchmark or ``--eval-file`` row into an EvalItem; raises ValueError on a row it cannot grade."""
    where = f"item {item_id}"
    kind = _detect_kind(row, where)
    if kind == "perplexity":
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{where}: a perplexity row needs a non-empty 'text'")
        return EvalItem(item_id, kind, group or kind, [], {"text": text})
    if kind == "fresh_eval_v1":
        if row["grader"]["type"] == "perplexity_only":
            return EvalItem(item_id, "perplexity", row.get("category", group or kind), [], {"text": row["text"]})
        grade_item(row, "")  # raises on a grader type build_prereg_eval does not know
        return EvalItem(item_id, kind, row.get("category", group or kind), _row_messages(row, where), row)
    messages = _row_messages(row, where)
    if kind == "ifeval":
        unknown = set(row["instruction_id_list"]) - set(IFEVAL_CHECKS)
        if unknown:
            raise ValueError(f"{where}: no checker for IFEval instructions {sorted(unknown)}")
        kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in row["kwargs"]]
        return EvalItem(
            item_id,
            kind,
            group or kind,
            messages,
            {"instruction_id_list": row["instruction_id_list"], "kwargs": kwargs},
        )
    if kind == "choice":
        labels, texts = _choices(row, where)
        answer = _choice_index(row, labels, texts, where)
        letters = string.ascii_uppercase[: len(texts)]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, texts, strict=True))
        last = messages[-1]["content"] + "\n\n" + options + CHOICE_SUFFIX
        return EvalItem(
            item_id,
            kind,
            group or kind,
            [*messages[:-1], {"role": "user", "content": last}],
            {"n_options": len(texts), "answer": answer},
        )
    answer = next((row[f] for f in ANSWER_FIELDS if f in row), None)
    if kind == "numeric":
        expected = _parse_number(answer)
        if expected is None:
            raise ValueError(f"{where}: numeric answer {answer!r} does not parse as a number")
        return EvalItem(item_id, kind, group or kind, _with_suffix(messages, NUMERIC_SUFFIX), {"expected": expected})
    answers = [answer] if isinstance(answer, str) else answer
    if not isinstance(answers, list) or not answers or not all(isinstance(a, str) and a.strip() for a in answers):
        raise ValueError(f"{where}: short_answer needs a non-empty answer string or list of strings")
    match = row.get("match", "normalized")
    if match not in ("normalized", "exact"):
        raise ValueError(f"{where}: 'match' must be 'normalized' or 'exact', got {match!r}")
    return EvalItem(
        item_id, kind, group or kind, _with_suffix(messages, SHORT_SUFFIX), {"answers": answers, "match": match}
    )


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


def _sha256_rows(rows: list[Any]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} is not a JSON object")
            rows.append(row)
    return rows


def load_prereg_task() -> Task:
    """fresh_eval_v1, all items, refused when its SHA-256 differs from the pre-registered digest."""
    digest = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        raise RuntimeError(f"{PREREG_PATH.name} has SHA-256 {digest}, not the pre-registered {PREREG_SHA256}")
    items = [parse_row(row, row["id"]) for row in _read_jsonl(PREREG_PATH)]
    return Task("fresh_eval_v1", items, {"path": PREREG_PATH.name, "file_sha256": digest, "n": len(items)})


def load_eval_file(path: Path) -> Task:
    raw = path.read_bytes()
    rows = _read_jsonl(path)
    if not rows:
        raise ValueError(f"{path} holds no rows")
    items = [parse_row(row, str(row.get("id", f"row{i}")), row.get("category")) for i, row in enumerate(rows)]
    kinds = {k: sum(1 for it in items if it.kind == k) for k in KINDS if any(it.kind == k for it in items)}
    return Task(
        "eval_file",
        items,
        {"path": str(path), "file_sha256": hashlib.sha256(raw).hexdigest(), "n": len(items), "kinds": kinds},
    )


def _seeded_indices(n_eligible: int, size: int, seed: int) -> list[int]:
    if size > n_eligible:
        raise ValueError(f"Requested {size} items but only {n_eligible} are eligible")
    return sorted(random.Random(seed).sample(range(n_eligible), size))


def load_hub_task(name: str, spec: HubSlice, seed: int, limit: int | None) -> Task:
    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    eligible = list(range(len(ds)))
    if spec is IFEVAL:
        eligible = [i for i in eligible if not IFEVAL_UNGRADABLE & set(ds[i]["instruction_id_list"])]
    picks = [eligible[j] for j in _seeded_indices(len(eligible), min(spec.size, limit or spec.size), seed)]
    rows = [ds[i] for i in picks]
    items = [parse_row(row, f"{name}:{i}", name) for i, row in zip(picks, rows, strict=True)]
    return Task(
        name,
        items,
        {
            **asdict(spec),
            "seed": seed,
            "n": len(items),
            "eligible": len(eligible),
            "indices": picks,
            "rows_sha256": _sha256_rows(rows),
        },
    )


def load_wikitext_task(tokenizer: PreTrainedTokenizerBase, seed: int, window: int, limit: int | None) -> Task:
    """Seeded non-overlapping windows of the test split's token stream, each BOS plus ``window - 1`` tokens."""
    spec = WIKITEXT103
    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    ids = tokenizer("".join(ds["text"]), add_special_tokens=False)["input_ids"]
    body = window - 1
    picks = _seeded_indices(len(ids) // body, min(spec.size, limit or spec.size), seed)
    items = [
        EvalItem(
            f"wikitext103:{p}",
            "perplexity",
            "wikitext103",
            [],
            {"ids": [tokenizer.bos_token_id, *ids[p * body : (p + 1) * body]]},
        )
        for p in picks
    ]
    return Task(
        "wikitext103",
        items,
        {**asdict(spec), "seed": seed, "window_tokens": window, "stream_tokens": len(ids), "window_indices": picks},
    )


def build_suite(
    tokenizer: PreTrainedTokenizerBase,
    seed: int,
    *,
    eval_file: Path | None = None,
    limit: int | None = None,
    ppl_window: int = ScoreSettings.ppl_window,
) -> list[Task]:
    """Every task of one run. ``limit`` caps each hub slice and WikiText for smoke runs, never a reported number."""
    prereg = load_prereg_task()
    if limit is not None:
        kept: dict[str, list[EvalItem]] = {}
        for it in prereg.items:
            kept.setdefault(it.group, []).append(it)
        prereg.items = [it for group in kept.values() for it in group[:limit]]
    tasks = [
        load_hub_task("gsm8k", GSM8K, seed, limit),
        load_hub_task("arc_challenge", ARC_CHALLENGE, seed, limit),
        load_hub_task("ifeval", IFEVAL, seed, limit),
        prereg,
        load_wikitext_task(tokenizer, seed, ppl_window, limit),
    ]
    if eval_file is not None:
        tasks.append(load_eval_file(eval_file))
    return tasks


# ---------------------------------------------------------------------------
# Model I/O: batched greedy generation, choice logits, token NLL
# ---------------------------------------------------------------------------


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _prompt_ids(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _pad_id(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> int:
    for candidate in (
        tokenizer.pad_token_id,
        getattr(model.generation_config, "pad_token_id", None),
        model.config.pad_token_id,
    ):
        if candidate is not None:
            return int(candidate)
    raise ValueError("Neither the tokenizer, the generation config nor the model config names a pad token")


def _stop_ids(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    configured = getattr(model.generation_config, "eos_token_id", None)
    ids = {tokenizer.eos_token_id, *(configured if isinstance(configured, list) else [configured])}
    return sorted(i for i in ids if i is not None)


def _batches(lengths: list[int], settings: ScoreSettings) -> list[list[int]]:
    """Index batches, longest first, each capped by ``batch_size`` and the prefill token and score budgets."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, pos = [], 0
    while pos < len(order):
        longest = max(1, lengths[order[pos]])
        caps = (
            settings.batch_size,
            settings.prefill_token_budget // longest,
            settings.attention_score_budget // longest**2,
        )
        size = max(1, min(caps))
        batches.append(order[pos : pos + size])
        pos += size
    return batches


class _EndNonFiniteRows(LogitsProcessor):
    """Ends a row whose next-token logits are not finite (greedy then picks the first stop id) and flags it: such a
    row can never yield a meaningful token, so decoding it to ``max_new_tokens`` would only spend time. A row that
    already emitted a stop id is done, and generate keeps feeding it padding that no circuit polynomial was fitted
    to: its logits are still kept finite but never flag it."""

    def __init__(self, stop_ids: list[int], batch_size: int, device: torch.device) -> None:
        self.stop_ids = torch.tensor(stop_ids, device=device)
        self.finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.flagged = torch.zeros(batch_size, dtype=torch.bool, device=device)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        self.finished |= torch.isin(input_ids[:, -1], self.stop_ids)
        bad = ~torch.isfinite(scores).all(dim=-1)
        self.flagged |= bad & ~self.finished
        forced = torch.full_like(scores, -math.inf)
        forced[:, self.stop_ids[0]] = 0.0
        return torch.where(bad[:, None], forced, scores)


@torch.inference_mode()
def generate(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[list[int]],
    max_new_tokens: int,
    settings: ScoreSettings,
) -> tuple[list[str], list[bool]]:
    """Greedy left-padded batched decoding: per prompt, in input order, the decoded completion and whether its
    logits went non-finite (the completion then ends there)."""
    pad = _pad_id(model, tokenizer)
    stop_ids = _stop_ids(model, tokenizer)
    config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=stop_ids, pad_token_id=pad)
    out = [""] * len(prompts)
    nonfinite = [False] * len(prompts)
    for batch in _batches([len(p) for p in prompts], settings):
        width = max(len(prompts[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, idx in enumerate(batch):
            input_ids[row, width - len(prompts[idx]) :] = torch.tensor(prompts[idx])
            attention_mask[row, width - len(prompts[idx]) :] = 1
        guard = _EndNonFiniteRows(stop_ids, len(batch), _device(model))
        generated = model.generate(
            input_ids=input_ids.to(_device(model)),
            attention_mask=attention_mask.to(_device(model)),
            generation_config=config,
            logits_processor=LogitsProcessorList([guard]),
        )
        for row, idx in enumerate(batch):
            out[idx] = tokenizer.decode(generated[row, width:], skip_special_tokens=True).strip()
            nonfinite[idx] = bool(guard.flagged[row])
    return out, nonfinite


@torch.inference_mode()
def last_token_logits(model: nn.Module, prompts: list[list[int]], settings: ScoreSettings) -> list[torch.Tensor]:
    """fp32 next-token logits after each prompt, from right-padded batches (causal, so padding never leaks back).
    The head runs only on each row's last token: full-sequence logits of a 128-row batch take ~13 GiB."""
    out: list[torch.Tensor] = [torch.empty(0)] * len(prompts)
    for batch in _batches([len(p) for p in prompts], settings):
        width = max(len(prompts[i]) for i in batch)
        input_ids = torch.zeros((len(batch), width), dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, idx in enumerate(batch):
            input_ids[row, : len(prompts[idx])] = torch.tensor(prompts[idx])
            attention_mask[row, : len(prompts[idx])] = 1
        hidden = model.base_model(
            input_ids=input_ids.to(_device(model)), attention_mask=attention_mask.to(_device(model)), use_cache=False
        ).last_hidden_state
        last = torch.tensor([len(prompts[idx]) - 1 for idx in batch], device=hidden.device)
        logits = model.get_output_embeddings()(hidden[torch.arange(len(batch), device=hidden.device), last])
        for row, idx in enumerate(batch):
            out[idx] = logits[row].float().cpu()
    return out


@torch.inference_mode()
def sequence_nll(model: nn.Module, ids: list[int]) -> tuple[float, int]:
    """Summed next-token NLL of ``ids`` (first token unscored) and the scored token count; NaN when logits are not
    finite."""
    if len(ids) < 2:
        raise ValueError("A perplexity sequence needs at least two tokens")
    input_ids = torch.tensor([ids], device=_device(model))
    logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1].float()
    if not torch.isfinite(logits).all():
        return math.nan, len(ids) - 1
    return float(F.cross_entropy(logits, input_ids[0, 1:], reduction="sum")), len(ids) - 1


def _letter_token_ids(tokenizer: PreTrainedTokenizerBase, n_options: int) -> list[list[int]]:
    """Per option letter, the single-token ids of ``"A"`` and ``" A"``."""
    ids = []
    for letter in string.ascii_uppercase[:n_options]:
        variants = [tokenizer.encode(v, add_special_tokens=False) for v in (letter, " " + letter)]
        if any(len(v) != 1 for v in variants):
            raise ValueError(f"Option letter {letter!r} is not a single token: {variants}")
        ids.append(sorted({v[0] for v in variants}))
    return ids


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _pct(passed: int, total: int) -> float | None:
    return 100.0 * passed / total if total else None


def _perplexity(nll: float, count: int) -> float | None:
    """exp(mean NLL); None when a window's logits were not finite or the mean overflows."""
    mean = nll / count
    return math.exp(mean) if math.isfinite(mean) and mean < 700.0 else None


def score_task(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    task: Task,
    settings: ScoreSettings,
    controller: FHECircuitController | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, float]]]:
    """Score one task: ``(summary, per-item records, per-forward CKKS telemetry of its perplexity windows)``."""
    records: list[dict[str, Any]] = []
    for kind, grader in GENERATIVE_GRADERS.items():
        items = [it for it in task.items if it.kind == kind]
        if not items:
            continue
        prompts = [_prompt_ids(tokenizer, it.messages) for it in items]
        responses, nonfinite = generate(model, tokenizer, prompts, settings.max_new_tokens[kind], settings)
        records += [
            {
                "task": task.name,
                "id": it.id,
                "kind": kind,
                "group": it.group,
                "response": resp,
                "nonfinite_logits": bad,
                **grader(it.target, resp),
            }
            for it, resp, bad in zip(items, responses, nonfinite, strict=True)
        ]

    choice_items = [it for it in task.items if it.kind == "choice"]
    if choice_items:
        logits = last_token_logits(model, [_prompt_ids(tokenizer, it.messages) for it in choice_items], settings)
        for it, row_logits in zip(choice_items, logits, strict=True):
            scores = torch.stack(
                [row_logits[ids].max() for ids in _letter_token_ids(tokenizer, it.target["n_options"])]
            )
            predicted = int(torch.argmax(scores)) if torch.isfinite(scores).all() else None
            records.append(
                {
                    "task": task.name,
                    "id": it.id,
                    "kind": "choice",
                    "group": it.group,
                    "predicted": None if predicted is None else string.ascii_uppercase[predicted],
                    "nonfinite_logits": predicted is None,
                    "passed": predicted == it.target["answer"],
                }
            )

    telemetry: list[dict[str, float]] = []
    nll, count, nonfinite = 0.0, 0, 0
    if controller is not None:
        controller.set_collect_aux(True)
    for it in (it for it in task.items if it.kind == "perplexity"):
        ids = it.target.get("ids") or [
            tokenizer.bos_token_id,
            *tokenizer(it.target["text"], add_special_tokens=False)["input_ids"],
        ]
        item_nll, item_count = sequence_nll(model, ids)
        nonfinite += int(not math.isfinite(item_nll))
        nll, count = nll + item_nll, count + item_count
        if controller is not None:
            telemetry.append(controller.collect_and_reset_aux()[1])
    if controller is not None:
        controller.set_collect_aux(False)

    summary: dict[str, Any] = {
        "n": len(records),
        "acc": _pct(sum(r["passed"] for r in records), len(records)),
        "nonfinite_items": sum(r["nonfinite_logits"] for r in records),
    }
    groups = sorted({r["group"] for r in records})
    if len(groups) > 1:
        summary["by_group"] = {}
        for g in groups:
            in_group = [r["passed"] for r in records if r["group"] == g]
            summary["by_group"][g] = {"n": len(in_group), "acc": _pct(sum(in_group), len(in_group))}
    ifeval = [f for r in records if r["kind"] == "ifeval" for f in r["instructions_followed"]]
    if ifeval:
        summary["instruction_level_acc"] = _pct(sum(ifeval), len(ifeval))
    if count:
        summary.update(ppl=_perplexity(nll, count), ppl_tokens=count, ppl_nonfinite_windows=nonfinite)
    return summary, records, telemetry


def score_suite(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    tasks: list[Task],
    settings: ScoreSettings,
    controller: FHECircuitController | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``({"tasks", "metrics", "ckks_telemetry"}, records)`` for one mode."""
    summaries: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    telemetry: list[dict[str, float]] = []
    for task in tasks:
        start = time.perf_counter()
        summary, task_records, task_telemetry = score_task(model, tokenizer, task, settings, controller)
        summaries[task.name] = {**summary, "wall_time_s": round(time.perf_counter() - start, 1)}
        records += task_records
        telemetry += task_telemetry
        logger.info("%s: %s", task.name, {k: v for k, v in summaries[task.name].items() if k != "by_group"})
    metrics = {TASK_METRICS[name]: s["acc"] for name, s in summaries.items() if name in TASK_METRICS}
    metrics["composite_fhe_accuracy"] = sum(metrics[TASK_METRICS[t]] for t in COMPOSITE_TASKS) / len(COMPOSITE_TASKS)
    metrics["wikitext103_ppl"] = summaries["wikitext103"]["ppl"]
    metrics["ifeval_instruction_acc"] = summaries["ifeval"].get("instruction_level_acc")
    metrics["fresh_calibration_ppl"] = summaries["fresh_eval_v1"].get("ppl")
    mean_telemetry = {k: sum(t[k] for t in telemetry) / len(telemetry) for k in telemetry[0]} if telemetry else None
    return {"tasks": summaries, "metrics": metrics, "ckks_telemetry": mean_telemetry}, records


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------


def _model_file(model_id: str, revision: str | None, filename: str) -> Path | None:
    local = Path(model_id)
    if local.is_dir():
        return local / filename if (local / filename).is_file() else None
    try:
        return Path(hf_hub_download(model_id, filename, revision=revision))
    except EntryNotFoundError:
        return None


def resolve_circuit(model_id: str, revision: str | None, preset: str, explicit: Path | None) -> Path:
    """The circuit file for ``model_id`` at ``preset``: ``explicit`` (a local file, else that path inside the model
    repository, such as ``circuits/p3.json``), else the checkpoint's ``fhe_circuit_config_<preset>.json`` or
    ``fhe_circuit_config.json``, else (base model only) the repository's calibrated base circuit. Raises when none
    exists or its preset differs."""
    if explicit is not None and not explicit.is_file():
        found_in_repo = _model_file(model_id, revision, explicit.as_posix())
        if found_in_repo is None:
            raise FileNotFoundError(f"--fhe-config {explicit} is neither a local file nor a file of {model_id}")
        explicit = found_in_repo
    candidates = (
        [explicit]
        if explicit is not None
        else [
            _model_file(model_id, revision, f"fhe_circuit_config_{preset}.json"),
            _model_file(model_id, revision, "fhe_circuit_config.json"),
            BASE_CIRCUIT_DIR / f"fhe_circuit_config_{preset}.json" if model_id == DEFAULT_BASE_MODEL else None,
        ]
    )
    path = next((p for p in candidates if p is not None and p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"No {preset} circuit for {model_id}: pass --fhe-config, ship fhe_circuit_config_{preset}.json with the "
            f"checkpoint, or (base model) commit the calibrated {BASE_CIRCUIT_DIR.name}/fhe_circuit_config_{preset}.json"
        )
    found = json.loads(path.read_text(encoding="utf-8")).get("preset")
    if found != preset:
        raise ValueError(f"{path} is a {found!r} circuit, but --preset is {preset!r}")
    return path


def describe_circuit(path: Path, cfg: FHECircuitConfig) -> dict[str, Any]:
    budget = compute_ckks_budget(cfg)
    return {
        "path": str(path),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "calibration_digest_sha256": cfg.calibration_digest_sha256,
        "preset": cfg.preset,
        "poly_alpha_in_file": cfg.poly_alpha,
        "mamba_decay_mode": cfg.mamba_decay_mode,
        "attn_mode": cfg.attn_mode,
        "ring_degree": cfg.ring_degree,
        "usable_levels_per_refresh": cfg.usable_levels_per_refresh,
        "total_ckks_levels": budget["total_ckks_levels"],
        "estimated_refreshes_per_token": budget["estimated_refreshes_per_token"],
        "levels_by_block_type": budget["levels_by_block_type"],
    }


def score_under_circuit(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    tasks: list[Task],
    settings: ScoreSettings,
    circuit_path: Path,
    exact_ops: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Install the circuit at alpha 1 in eval mode (no training clamp), score, and restore the stock modules.
    ``exact_ops`` overrides the op families the circuit file holds exact."""
    cfg = FHECircuitConfig.load(circuit_path)
    exact_ops = cfg.exact_ops if exact_ops is None else exact_ops
    circuit = {**describe_circuit(circuit_path, cfg), "exact_ops": sorted(exact_ops)}
    device = _device(model)
    controller = install_fhe_circuit(model, cfg)
    try:
        controller.set_alpha(1.0, exact_ops=exact_ops)
        model.to(device).eval()
        body, records = score_suite(model, tokenizer, tasks, settings, controller)
    finally:
        controller.unwrap_fhe_circuit()
    if body["ckks_telemetry"] is not None:
        body["ckks_telemetry"].update(
            total_ckks_levels=circuit["total_ckks_levels"],
            estimated_refreshes_per_token=circuit["estimated_refreshes_per_token"],
        )
    return body, records, circuit


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def load_model(model_id: str, revision: str | None) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)
    finalize_loaded_model(model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), tokenizer


def write_report(
    out: Path,
    *,
    model_id: str,
    revision: str | None,
    seed: int,
    tasks: list[Task],
    settings: ScoreSettings,
    limit: int | None,
    plain: dict[str, Any] | None,
    fhe: dict[str, Any] | None,
    circuit: dict[str, Any] | None,
    records: list[dict[str, Any]],
    timing: dict[str, float],
) -> dict[str, Any]:
    """Assemble the report of one model and seed (either mode may be absent), write it to ``out`` and its
    per-item records to ``<out stem>.responses.jsonl``; returns the report."""
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "model": model_id,
        "revision": revision,
        "seed": seed,
        "mode": "both" if plain and fhe else ("fhe" if fhe else "plaintext"),
        "preset": circuit["preset"] if circuit else None,
        "fhe_config_sha256": circuit["file_sha256"] if circuit else None,
        "metrics": fhe["metrics"] if fhe else None,
        "ckks_telemetry": fhe["ckks_telemetry"] if fhe else None,
        "plaintext_check": plain["metrics"] if plain else None,
        "tasks": {"plaintext": plain["tasks"] if plain else None, "fhe": fhe["tasks"] if fhe else None},
        "circuit": circuit,
        "suite": {t.name: t.provenance for t in tasks},
        "limit": limit,
        "settings": {
            **asdict(settings),
            "decoding": "greedy",
            "enable_thinking": False,
            "dtype": "bfloat16",
            "seed_controls": "which GSM8K/ARC/IFEval items and WikiText windows are drawn",
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "deviations_from_spec_4_2": DEVIATIONS,
        "env": {
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "timing": timing,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    responses = out.with_suffix(".responses.jsonl")
    responses.write_text("".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8")
    logger.info("Wrote %s and %s", out, responses)
    return report


def resolve_revision(model_id: str, revision: str | None) -> str | None:
    return revision or (DEFAULT_BASE_REVISION if model_id == DEFAULT_BASE_MODEL else None)


def run_eval(
    model_id: str,
    out: Path,
    *,
    seed: int = 0,
    mode: str = "both",
    preset: str = "medium",
    fhe_config: Path | None = None,
    eval_file: Path | None = None,
    revision: str | None = None,
    limit: int | None = None,
    settings: ScoreSettings | None = None,
    exact_ops: list[str] | None = None,
) -> dict[str, Any]:
    """Score ``model_id`` in ``mode`` and write ``out`` plus ``<out stem>.responses.jsonl``; returns the report."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    settings = settings or ScoreSettings()
    start = time.perf_counter()
    revision = resolve_revision(model_id, revision)
    circuit_path = resolve_circuit(model_id, revision, preset, fhe_config) if mode != "plaintext" else None
    torch.manual_seed(seed)
    model, tokenizer = load_model(model_id, revision)
    tasks = build_suite(tokenizer, seed, eval_file=eval_file, limit=limit, ppl_window=settings.ppl_window)
    timing = {"load_s": round(time.perf_counter() - start, 1)}

    plain, fhe, circuit, records = None, None, None, []
    if mode in ("plaintext", "both"):
        t0 = time.perf_counter()
        plain, plain_records = score_suite(model, tokenizer, tasks, settings)
        records += [{"mode": "plaintext", **r} for r in plain_records]
        timing["plaintext_s"] = round(time.perf_counter() - t0, 1)
    if circuit_path is not None:
        t0 = time.perf_counter()
        fhe, fhe_records, circuit = score_under_circuit(model, tokenizer, tasks, settings, circuit_path, exact_ops)
        records += [{"mode": "fhe", **r} for r in fhe_records]
        timing["fhe_s"] = round(time.perf_counter() - t0, 1)
    timing["wall_s"] = round(time.perf_counter() - start, 1)
    return write_report(
        out,
        model_id=model_id,
        revision=revision,
        seed=seed,
        tasks=tasks,
        settings=settings,
        limit=limit,
        plain=plain,
        fhe=fhe,
        circuit=circuit,
        records=records,
        timing=timing,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EVAL_FILE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Hub ID or local path of a NemotronHForCausalLM checkpoint")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="selects the GSM8K/ARC/IFEval items and WikiText windows (decoding stays greedy)",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="both",
        help="plaintext: stock ops; fhe: the polynomial circuit at alpha 1; both: one load, both",
    )
    parser.add_argument("--preset", choices=tuple(PRESETS), default="medium", help="CKKS degree budget of the circuit")
    parser.add_argument(
        "--fhe-config",
        type=Path,
        default=None,
        help="circuit JSON: a local path, else a path inside the model repo (circuits/p3.json); "
        "default: the checkpoint's own, or the repository's base calibration",
    )
    parser.add_argument(
        "--exact-ops",
        type=lambda v: [op for op in v.split(",") if op],
        default=None,
        help=f"comma-separated op families the circuit holds exact, of {','.join(OP_FAMILIES)}; '' holds none; "
        "default: the circuit file's own exact_ops",
    )
    parser.add_argument("--eval-file", type=Path, default=None, help="extra JSONL items (formats below)")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="report path; default <tmp>/fhe_nemotron_eval/<model>_seed<seed>_<mode>.json",
    )
    parser.add_argument("--revision", default=None, help="Hub revision; defaults to the pinned base revision")
    parser.add_argument("--limit", type=int, default=None, help="cap items per task for a smoke run")
    parser.add_argument("--batch-size", type=int, default=ScoreSettings.batch_size)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    out = args.out or Path(
        tempfile.gettempdir(),
        "fhe_nemotron_eval",
        f"{args.model.strip('/').replace('/', '__')}_seed{args.seed}_{args.mode}.json",
    )
    report = run_eval(
        args.model,
        out,
        seed=args.seed,
        mode=args.mode,
        preset=args.preset,
        fhe_config=args.fhe_config,
        eval_file=args.eval_file,
        revision=args.revision,
        limit=args.limit,
        settings=ScoreSettings(batch_size=args.batch_size),
        exact_ops=args.exact_ops,
    )
    logger.info("fhe metrics: %s", json.dumps(report["metrics"]))
    logger.info("plaintext metrics: %s", json.dumps(report["plaintext_check"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
