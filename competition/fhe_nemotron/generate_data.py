#!/usr/bin/env python3
"""FHE distillation corpus pipeline (WS3).

Builds a contamination-audited chat corpus (`train.jsonl` + disjoint `calib.jsonl`) for distilling
`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` into its polynomial-circuit student. Rows are standard chat
`messages` (system/user/assistant) so `tokenizer.apply_chat_template(..., enable_thinking=False)` in
`train_fhe_distill.py` consumes them directly.

Sources (full mode targets, before filtering):
  1. Nebius Token Factory synthesis (~36k): two-stage author -> teacher (`nebius_synth.py`), hard USD cap.
  2. SmolTalk2 `no_think` SFT replay (~36k): chat, instruction following, rewriting, tool use, math,
     science, multilingual.
  3. Pretraining-text replay (~19k) as continuation chats: FineWeb-Edu, English Wikipedia (biased toward
     non-ASCII names), WikiText-103 *train*, FineWeb-2 in 12 languages.

Then: length/quality filter -> Nemotron token-length cap -> internal exact + MinHash near-dup removal ->
contamination audit (`dedup_verify.py`: GSM8K test, ARC-Challenge test, IFEval, WikiText-103 test,
fresh_eval_v1) -> disjoint calib split -> independent re-audit of the final files (must be 0) -> optional
private HF upload. Staging lives outside git (default `/tmp/fhe_nemotron_data/`); only the small JSON
reports go to `results/data/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import nebius_synth  # noqa: E402
from dedup_verify import (  # noqa: E402
    DEFAULT_EVAL_CACHE,
    DEFAULT_FRESH_EVAL,
    audit_and_clean_jsonl,
    build_eval_index,
    load_env_secret,
    load_jsonl_rows,
    minhash_near_duplicates,
    normalize_text,
    row_canonical_hash,
    sha256_file,
    sha256_str,
    validate_training_row,
)

DEFAULT_OUTPUT_DIR = Path("/tmp/fhe_nemotron_data")
RESULTS_DIR = _THIS_DIR / "results" / "data"
STUDENT_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
STUDENT_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"

TRAIN_SEED = 90210777  # disjoint from fresh_eval_v1's 20261209
MAX_CONVERSATION_CHARS = 9000
MAX_TOKENS = 2048  # Nemotron chat-template tokens; longer rows are dropped, not truncated
MIN_ASSISTANT_CHARS = 24

# (split, full-mode target rows, domain, license)
SMOLTALK2_SPLITS: list[tuple[str, int, str, str]] = [
    ("smoltalk_smollm3_smol_magpie_ultra_no_think", 7000, "instruction_chat", "Apache-2.0"),
    ("OpenHermes_2.5_no_think", 5000, "instruction_chat", "Apache-2.0"),
    ("tulu_3_sft_personas_instruction_following_no_think", 4000, "instruction_following", "ODC-BY"),
    ("smoltalk_smollm3_systemchats_30k_no_think", 3000, "instruction_chat", "Apache-2.0"),
    ("OpenThoughts3_1.2M_no_think_no_think", 3000, "math_reasoning", "Apache-2.0"),
    ("smoltalk_multilingual_8languages_lang_5_no_think", 2500, "multilingual_chat", "Apache-2.0"),
    ("smoltalk_smollm3_everyday_conversations_no_think", 2000, "instruction_chat", "Apache-2.0"),
    ("xlam_traces_no_think", 2000, "tool_use", "CC-BY-4.0"),
    ("hermes_function_calling_v1_no_think", 1500, "tool_use", "Apache-2.0"),
    ("Mixture_of_Thoughts_science_no_think", 1500, "stem_reasoning", "Apache-2.0"),
    ("smoltalk_smollm3_explore_instruct_rewriting_no_think", 1500, "rewriting", "Apache-2.0"),
    ("smoltalk_smollm3_smol_summarize_no_think", 1500, "summarization", "Apache-2.0"),
    ("smoltalk_smollm3_smol_rewrite_no_think", 1000, "rewriting", "Apache-2.0"),
    ("table_gpt_no_think", 500, "structured_data", "MIT"),
]
SMOLTALK2_FULL = sum(n for _, n, _, _ in SMOLTALK2_SPLITS)

FINEWEB2_LANGS = ["jpn_Jpan", "deu_Latn", "fra_Latn", "spa_Latn", "rus_Cyrl", "cmn_Hani", "kor_Hang",
                  "vie_Latn", "por_Latn", "ita_Latn", "pol_Latn", "tur_Latn"]
# (name, full-mode target rows)
REPLAY_TARGETS = {"fineweb_edu": 8000, "wikipedia_en": 5000, "wikitext103_train": 2000, "fineweb2": 3600}
REPLAY_FULL = sum(REPLAY_TARGETS.values())
NEBIUS_FULL = 36000

_REFUSAL_PATTERNS = re.compile(
    r"(?i)\b(i cannot assist with that|as an ai language model, i cannot|i'?m sorry, but i can'?t help with that|"
    r"i must decline to fulfill this request|i cannot fulfill this request)\b"
)
_NON_ASCII_LETTER = re.compile(r"[À-ɏḀ-ỿ]")  # Latin letters with diacritics/macrons


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def make_corpus_row(*, messages: list[dict[str, str]], source: str, domain: str, generator_model: str,
                    license_str: str) -> dict[str, Any]:
    clean = [
        {"role": str(m["role"]).strip(), "content": str(m["content"]).strip()}
        for m in messages
        if isinstance(m, dict) and m.get("role") and isinstance(m.get("content"), str) and m["content"].strip()
    ]
    row = {"messages": clean, "source": source, "domain": domain, "generator_model": generator_model,
           "license": license_str}
    row["row_hash"] = row_canonical_hash(row)
    return row


def is_acceptable(row: dict[str, Any]) -> bool:
    ok, _ = validate_training_row(row)
    if not ok:
        return False
    msgs = row["messages"]
    total = sum(len(m["content"]) for m in msgs)
    last = msgs[-1]["content"]
    if not 60 <= total <= MAX_CONVERSATION_CHARS or len(last) < MIN_ASSISTANT_CHARS:
        return False
    if _REFUSAL_PATTERNS.search(last) or "<think>" in last or "</think>" in last:
        return False
    return True


def _clean_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


# ---------------------------------------------------------------------------
# HF replay
# ---------------------------------------------------------------------------


def iter_hf(dataset: str, config: str | None, split: str, hf_token: str | None, *, seed: int,
            buffer_size: int = 5000) -> Iterator[dict[str, Any]]:
    """Shuffled streaming iterator over a *train* split."""
    if split.lower() in ("test", "validation", "val", "dev"):
        raise ValueError(f"Refusing to read non-train split {split!r} from {dataset}")
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split, streaming=True, token=hf_token)
    yield from ds.shuffle(seed=seed, buffer_size=buffer_size)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _cached(path: Path, target: int, build) -> list[dict[str, Any]]:
    if path.is_file():
        rows = load_jsonl_rows(path)
        if len(rows) >= target:
            return rows[:target]
    rows = build()
    _write_jsonl(path, rows)
    return rows


def _smoltalk_row(raw: dict[str, Any], split: str, domain: str, lic: str) -> dict[str, Any] | None:
    raw_msgs = raw.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    msgs: list[dict[str, str]] = []
    ctk = raw.get("chat_template_kwargs") or {}
    sys_parts = []
    if isinstance(ctk, dict):
        ci = ctk.get("custom_instructions")
        if isinstance(ci, str) and ci.strip():
            sys_parts.append(ci.strip())
        tools = ctk.get("xml_tools")
        if isinstance(tools, list) and tools:
            sys_parts.append("You have access to the following tools. Emit tool calls inside "
                             "<tool_call>...</tool_call>:\n" + "\n".join(str(t).strip() for t in tools))
    if sys_parts and not any(isinstance(m, dict) and m.get("role") == "system" for m in raw_msgs):
        msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})
    for m in raw_msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            return None
        content = m.get("content")
        if not isinstance(content, str):
            return None
        if m["role"] == "assistant":
            content = _clean_think_tags(content)
        if not content.strip():
            return None
        msgs.append({"role": m["role"], "content": content})
    row = make_corpus_row(messages=msgs, source=f"HuggingFaceTB/smoltalk2:SFT/{split}", domain=domain,
                          generator_model="upstream:smoltalk2", license_str=lic)
    return row if is_acceptable(row) else None


def fetch_smoltalk2(scale: float, hf_token: str | None, ckpt_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for split, full_n, domain, lic in SMOLTALK2_SPLITS:
        target = max(1, round(full_n * scale))

        def build(split=split, target=target, domain=domain, lic=lic) -> list[dict[str, Any]]:
            got: list[dict[str, Any]] = []
            for i, raw in enumerate(iter_hf("HuggingFaceTB/smoltalk2", "SFT", split, hf_token,
                                            seed=TRAIN_SEED + stable_int(split) % 10000)):
                row = _smoltalk_row(raw, split, domain, lic)
                if row is not None:
                    got.append(row)
                if len(got) >= target or i > target * 8:
                    break
            return got

        rows = _cached(ckpt_dir / f"smoltalk2__{split}.jsonl", target, build)
        print(f"[WS3] smoltalk2/{split}: {len(rows)}/{target}", flush=True)
        out.extend(rows)
    return out


_CONT_PROMPTS = [
    "Continue the following passage naturally in the same style and language without repeating it:\n\n",
    "Complete the next section of this excerpt:\n\n",
    "Keep writing this text from where it stops:\n\n",
]


def passage_to_row(passage: str, *, source: str, license_str: str, rng: random.Random) -> dict[str, Any] | None:
    """Split prose into a user prefix + assistant continuation (works for spaceless scripts too)."""
    text = re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n{2,}", "\n", passage)).strip()
    ascii_frac = sum(c.isascii() for c in text[:2000]) / max(1, min(len(text), 2000))
    max_chars = 3600 if ascii_frac > 0.8 else 1400
    min_chars = 420 if ascii_frac > 0.8 else 200
    if len(text) < min_chars:
        return None
    if len(text) > max_chars:
        cut = max(text.rfind(". ", 0, max_chars), text.rfind("。", 0, max_chars))
        text = text[: cut + 1] if cut > max_chars // 3 else text[:max_chars]
    target = int(len(text) * rng.uniform(0.25, 0.38))
    cands = [p for p in (text.find(". ", target), text.find("。", target), text.find("\n", target))
             if p != -1 and p < int(len(text) * 0.6)]
    if cands:
        pos = min(cands) + 1
    else:
        sp = text.find(" ", target)
        pos = sp if ascii_frac > 0.8 and sp != -1 else target
    prefix, cont = text[:pos].strip(), text[pos:].strip()
    if len(prefix) < min_chars // 4 or len(cont) < min_chars // 2:
        return None
    row = make_corpus_row(
        messages=[{"role": "user", "content": rng.choice(_CONT_PROMPTS) + prefix},
                  {"role": "assistant", "content": cont}],
        source=source, domain="pretraining_replay", generator_model="upstream:pretraining_replay",
        license_str=license_str,
    )
    return row if is_acceptable(row) else None


def fetch_replay(scale: float, hf_token: str | None, ckpt_dir: Path) -> list[dict[str, Any]]:
    rng = random.Random(TRAIN_SEED + 333)
    t = {k: max(1, round(v * scale)) for k, v in REPLAY_TARGETS.items()}

    def take(it: Iterator[dict[str, Any]], target: int, to_row, limit_mult: int = 6) -> list[dict[str, Any]]:
        got = []
        for i, raw in enumerate(it):
            row = to_row(raw)
            if row is not None:
                got.append(row)
            if len(got) >= target or i > target * limit_mult:
                break
        return got

    def fineweb_edu() -> list[dict[str, Any]]:
        it = iter_hf("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", hf_token, seed=TRAIN_SEED + 401)
        return take(it, t["fineweb_edu"], lambda r: passage_to_row(
            r.get("text", ""), source="HuggingFaceFW/fineweb-edu:sample-10BT/train", license_str="ODC-By-1.0",
            rng=rng) if (r.get("int_score") or 3) >= 3 else None)

    def wikipedia() -> list[dict[str, Any]]:
        # 40% of rows must contain diacritic/macron Latin letters (romanized names, places) in the passage.
        need_rare = int(t["wikipedia_en"] * 0.4)
        rare, plain = [], []
        it = iter_hf("wikimedia/wikipedia", "20231101.en", "train", hf_token, seed=TRAIN_SEED + 457)
        for i, r in enumerate(it):
            row = passage_to_row(r.get("text", ""), source="wikimedia/wikipedia:20231101.en/train",
                                 license_str="CC-BY-SA-4.0", rng=rng)
            if row is None:
                continue
            if _NON_ASCII_LETTER.search(" ".join(m["content"] for m in row["messages"])):
                if len(rare) < need_rare or len(rare) + len(plain) < t["wikipedia_en"]:
                    rare.append(row)
            elif len(plain) < t["wikipedia_en"] - need_rare:
                plain.append(row)
            if len(rare) + len(plain) >= t["wikipedia_en"] or i > t["wikipedia_en"] * 20:
                break
        return rare + plain

    def wikitext_train() -> list[dict[str, Any]]:
        # Articles start at top-level "= Title =" lines; group lines per article. Train split only.
        it = iter_hf("Salesforce/wikitext", "wikitext-103-raw-v1", "train", hf_token, seed=0, buffer_size=1)
        got, buf = [], []

        def flush() -> None:
            if buf:
                row = passage_to_row(" ".join(buf), source="Salesforce/wikitext:wikitext-103-raw-v1/train",
                                     license_str="CC-BY-SA-3.0", rng=rng)
                if row is not None and rng.random() < 0.35:  # thin out to spread across articles
                    got.append(row)
                buf.clear()

        for r in it:
            line = (r.get("text") or "").strip()
            if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
                flush()
            elif line and not line.startswith("="):
                buf.append(line)
                if sum(map(len, buf)) >= 3000:
                    flush()
            if len(got) >= t["wikitext103_train"]:
                break
        return got

    def fineweb2() -> list[dict[str, Any]]:
        per = max(1, t["fineweb2"] // len(FINEWEB2_LANGS))
        got = []
        for lang in FINEWEB2_LANGS:
            it = iter_hf("HuggingFaceFW/fineweb-2", lang, "train", hf_token, seed=TRAIN_SEED + stable_int(lang) % 997,
                         buffer_size=2000)
            got += take(it, per, lambda r, lang=lang: passage_to_row(
                r.get("text", ""), source=f"HuggingFaceFW/fineweb-2:{lang}/train", license_str="ODC-By-1.0",
                rng=rng))
        return got

    out = []
    for name, build in [("fineweb_edu", fineweb_edu), ("wikipedia_en", wikipedia),
                        ("wikitext103_train", wikitext_train), ("fineweb2", fineweb2)]:
        rows = _cached(ckpt_dir / f"replay__{name}.jsonl", t[name], build)
        print(f"[WS3] replay/{name}: {len(rows)}/{t[name]}", flush=True)
        out.extend(rows)
    return out


# ---------------------------------------------------------------------------
# Nebius synthesis -> rows
# ---------------------------------------------------------------------------


def synthesize_nebius(target: int, api_key: str, ckpt_dir: Path, *, cap_usd: float, concurrency: int,
                      seed: int, receipt_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prices = nebius_synth.fetch_prices(api_key)
    models = [nebius_synth.AUTHOR_MODEL] + [m for m, _, _ in nebius_synth.TEACHER_MODELS]
    missing = [m for m in models if m not in prices]
    if missing:
        raise RuntimeError(f"Nebius models missing from /v1/models pricing: {missing}")
    ledger = nebius_synth.SpendLedger.load(receipt_path, cap_usd, prices)
    print(f"[WS3] Nebius ledger: ${ledger.spent_usd:.4f} already spent of ${cap_usd} cap", flush=True)
    client = nebius_synth.NebiusClient(api_key, ledger)
    # ~10% of answers get filtered (length, refusal, truncation), so author a little extra.
    prompts = nebius_synth.author_prompts(client, int(target * 1.1), ckpt_dir / "nebius_prompts.jsonl",
                                          seed=seed, concurrency=concurrency)
    print(f"[WS3] Nebius authored prompts: {len(prompts)} (${ledger.spent_usd:.4f})", flush=True)
    answers = nebius_synth.answer_prompts(client, prompts, ckpt_dir / "nebius_answers.jsonl",
                                          concurrency=concurrency)
    by_id = {p["prompt_id"]: p for p in prompts}
    rows, drops = [], Counter()
    for a in answers:
        if a.get("finish_reason") != "stop":
            drops[f"finish_{a.get('finish_reason')}"] += 1
            continue
        p = by_id[a["prompt_id"]]
        msgs = ([{"role": "system", "content": p["system_prompt"]}] if p["system_prompt"] else []) + [
            {"role": "user", "content": p["user_prompt"]},
            {"role": "assistant", "content": _clean_think_tags(a["content"])},
        ]
        row = make_corpus_row(messages=msgs, source=f"nebius_synthetic:{p['category']}", domain=p["category"],
                              generator_model=f"nebius:{a['model']}",
                              license_str="Synthetic; teacher model output, see model licenses")
        if is_acceptable(row):
            rows.append(row)
        else:
            drops["quality"] += 1
        if len(rows) >= target:
            break
    receipt = ledger.receipt()
    receipt["stats"] = {"prompts_authored": len(prompts), "answers": len(answers), "rows_kept": len(rows),
                        "dropped": dict(drops), "client_errors": dict(client.errors)}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[WS3] Nebius rows: {len(rows)} | spend ${receipt['totals']['estimated_usd']}", flush=True)
    return rows, receipt


# ---------------------------------------------------------------------------
# Token lengths, split, stats
# ---------------------------------------------------------------------------


def load_student_tokenizer(hf_token: str | None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(STUDENT_MODEL, revision=STUDENT_REVISION, token=hf_token)


def chat_token_len(tok, row: dict[str, Any]) -> int:
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    return len(tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False, return_dict=False))


def split_train_calib(rows: list[dict[str, Any]], calib_count: int, seed: int) -> tuple[list, list]:
    """Domain-stratified calib split, disjoint from train by row hash and by first user prompt."""
    rng = random.Random(seed + 777)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_domain[r["domain"]].append(r)
    calib, train = [], []
    for d in sorted(by_domain):
        bucket = by_domain[d]
        rng.shuffle(bucket)
        share = min(len(bucket) - 1, round(calib_count * len(bucket) / len(rows)))
        calib.extend(bucket[:share])
        train.extend(bucket[share:])

    def first_user(r: dict[str, Any]) -> str:
        return next(sha256_str(normalize_text(m["content"])) for m in r["messages"] if m["role"] == "user")

    train_prompts = {first_user(r) for r in train}
    calib = [r for r in calib if first_user(r) not in train_prompts]
    assert not ({r["row_hash"] for r in train} & {r["row_hash"] for r in calib})
    rng.shuffle(train)
    rng.shuffle(calib)
    return train, calib


def length_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {}
    s = sorted(values)
    pct = lambda q: s[min(len(s) - 1, int(q * len(s)))]  # noqa: E731
    return {"rows": len(s), "total": sum(s), "mean": round(statistics.fmean(s), 1), "min": s[0], "p50": pct(0.5),
            "p90": pct(0.9), "p99": pct(0.99), "max": s[-1]}


# ---------------------------------------------------------------------------
# HF upload
# ---------------------------------------------------------------------------


def build_dataset_card(repo_id: str, m: dict[str, Any]) -> str:
    src_lines = "\n".join(f"| `{k}` | {v:,} |" for k, v in sorted(m["rows_by_source"].items(), key=lambda x: -x[1]))
    n = m["nebius"]["totals"]
    return f"""---
license: other
task_categories:
- text-generation
tags:
- distillation
- nemotron
- fhe
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: calib
    path: data/calib.jsonl
---

# {repo_id}

Distillation corpus for adapting `{STUDENT_MODEL}` to a CKKS-friendly polynomial circuit. Rows are chat
`messages` (system/user/assistant), rendered with the student's chat template (`enable_thinking=False`).

| Split | Rows | SHA-256 |
|---|---:|---|
| train | {m['splits']['train']['rows']:,} | `{m['splits']['train']['sha256']}` |
| calib | {m['splits']['calib']['rows']:,} | `{m['splits']['calib']['sha256']}` |

## Sources

| Source | Rows |
|---|---:|
{src_lines}

Synthetic rows: user requests written by `{nebius_synth.AUTHOR_MODEL}` from a topic/format seed grid, answered by
{", ".join(f"`{x}`" for x, _, _ in nebius_synth.TEACHER_MODELS)} on Nebius Token Factory
({n['prompt_tokens']:,} input / {n['completion_tokens']:,} output tokens). Replay rows come from the *train*
splits of the listed datasets under their original licenses. Pretraining text is framed as a continuation chat.

## Decontamination

`dedup_verify.py` (normalized exact SHA-256, 13-gram substring, 13-gram Jaccard >= 0.15) against GSM8K test,
ARC-Challenge test, IFEval, WikiText-103 test and a private pre-registered eval. Every flagged row was removed;
the final files re-audit with exact = {m['dedup']['final_exact_overlaps']} and 13-gram =
{m['dedup']['final_ngram13_overlaps']} overlaps. Internal exact and MinHash (9-char shingles, Jaccard >= 0.8) near-duplicates
were also removed.
"""


def push_private(repo_id: str, stage_dir: Path, manifest: dict[str, Any], hf_token: str) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.dataset_info(repo_id)
    if not info.private:
        raise RuntimeError(f"{repo_id} exists and is PUBLIC; refusing to upload")
    up = stage_dir / "hf_upload"
    (up / "data").mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "calib.jsonl"):
        (up / "data" / name).unlink(missing_ok=True)
        (up / "data" / name).hardlink_to(stage_dir / name)
    (up / "README.md").write_text(build_dataset_card(repo_id, manifest), encoding="utf-8")
    for name in ("dedup_report.json", "nebius_receipt.json"):
        (up / name).write_text((RESULTS_DIR / name).read_text())
    commit = api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(up),
                               commit_message=f"Distillation corpus: {manifest['total_rows']} rows")
    info = api.dataset_info(repo_id, revision=commit.oid)
    return {"repo_id": repo_id, "private": bool(api.dataset_info(repo_id).private), "revision_sha": commit.oid,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "files": sorted(s.rfilename for s in info.siblings)}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    out = args.output_dir.resolve()
    repo_root = _THIS_DIR.parents[1]
    if out.is_relative_to(repo_root):
        raise ValueError(f"Refusing to stage dataset files inside the git repo ({out})")
    ckpt = out / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hf_token = load_env_secret("HF_TOKEN")
    t0 = time.time()
    scale = args.scale

    nebius_target = round(NEBIUS_FULL * scale)
    receipt_path = RESULTS_DIR / "nebius_receipt.json"  # one ledger across every run, smoke included
    smol = fetch_smoltalk2(scale, hf_token, ckpt)
    replay = fetch_replay(scale, hf_token, ckpt)
    neb_rows, receipt = [], {"totals": {"estimated_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0}}
    if nebius_target:
        key = load_env_secret("NEBIUS_API_KEY")
        if not key:
            raise RuntimeError("NEBIUS_API_KEY not found")
        neb_rows, receipt = synthesize_nebius(nebius_target, key, ckpt, cap_usd=args.nebius_cap_usd,
                                              concurrency=args.concurrency, seed=args.seed,
                                              receipt_path=receipt_path)
    combined = smol + replay + neb_rows
    print(f"[WS3] combined: {len(combined)} rows", flush=True)

    # Token-length cap with the student's own chat template.
    tok = load_student_tokenizer(hf_token)
    lens = {}
    kept = []
    for r in combined:
        n = chat_token_len(tok, r)
        if n <= MAX_TOKENS:
            lens[r["row_hash"]] = n
            kept.append(r)
    dropped_long = len(combined) - len(kept)

    # Internal exact + MinHash near-duplicate removal on user turns.
    seen, uniq = set(), []
    for r in kept:
        if r["row_hash"] not in seen:
            seen.add(r["row_hash"])
            uniq.append(r)
    exact_internal = len(kept) - len(uniq)
    near = minhash_near_duplicates(
        ["\n".join(m["content"] for m in r["messages"] if m["role"] == "user") for r in uniq],
        threshold=0.8, seed=args.seed)
    uniq = [r for i, r in enumerate(uniq) if i not in near]
    print(f"[WS3] dropped: >{MAX_TOKENS} tok={dropped_long}, exact dup={exact_internal}, minhash={len(near)}",
          flush=True)

    raw_path = out / "raw_combined.jsonl"
    _write_jsonl(raw_path, uniq)

    # Contamination audit: remove every flagged row.
    index = build_eval_index(fresh_eval_path=args.fresh_eval, include_hf_evals=True, cache_dir=args.eval_cache_dir)
    clean_path = out / "clean_combined.jsonl"
    audit = audit_and_clean_jsonl(raw_path, index, clean_out_path=clean_path,
                                  report_out_path=out / "dedup_audit_pass1.json")
    clean = load_jsonl_rows(clean_path)
    print(f"[WS3] contamination audit removed {audit['counts']['removed_contaminated']} rows", flush=True)

    train, calib = split_train_calib(clean, round(args.calib_rows * min(scale, 1)) or 1, args.seed)
    train_path, calib_path = out / "train.jsonl", out / "calib.jsonl"
    _write_jsonl(train_path, train)
    _write_jsonl(calib_path, calib)

    # Independent re-audit of the exact files that ship (fresh index, no cleaning).
    index2 = build_eval_index(fresh_eval_path=args.fresh_eval, include_hf_evals=True, cache_dir=args.eval_cache_dir)
    final = {name: audit_and_clean_jsonl(p, index2, dedup_internal=True)
             for name, p in (("train", train_path), ("calib", calib_path))}
    final_exact = sum(f["counts"]["removed_exact_overlap"] for f in final.values())
    final_ngram = sum(f["counts"]["removed_ngram13_overlap"] for f in final.values())
    final_jacc = sum(f["counts"]["removed_jaccard_overlap"] for f in final.values())
    final_dups = sum(f["counts"]["removed_internal_duplicates"] for f in final.values())
    if final_exact or final_ngram or final_jacc or final_dups:
        raise RuntimeError(f"Final re-audit not clean: exact={final_exact} ngram={final_ngram} "
                           f"jaccard={final_jacc} dups={final_dups}")
    cross = {r["row_hash"] for r in train} & {r["row_hash"] for r in calib}

    dedup_report = {
        "schema_version": 2,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": "competition/fhe_nemotron/dedup_verify.py",
        "benchmarks": audit["eval_benchmarks"],
        "pre_audit_filters": {"rows_in": len(combined), "dropped_over_max_tokens": dropped_long,
                              "max_tokens": MAX_TOKENS, "internal_exact_duplicates": exact_internal,
                              "internal_minhash_near_duplicates": len(near),
                              "minhash": {"shingle": "9-char shingles of user turns (NFKC, lowercased)", "num_perm": 128,
                                          "bands": 16, "rows_per_band": 8, "jaccard_threshold": 0.8}},
        "pass1_remove": {k: audit[k] for k in ("config", "counts", "contamination_by_eval_source",
                                               "post_clean_verification", "sample_flagged_rows")},
        "final_reaudit": {name: {"file_sha256": f["input_sha256"], "counts": f["counts"],
                                 "exact_overlaps": f["counts"]["removed_exact_overlap"],
                                 "ngram13_overlaps": f["counts"]["removed_ngram13_overlap"],
                                 "jaccard_overlaps": f["counts"]["removed_jaccard_overlap"]}
                          for name, f in final.items()},
        "final_overlaps_total": final_exact + final_ngram + final_jacc,
        "train_calib_row_hash_overlap": len(cross),
    }

    def src_key(r: dict[str, Any]) -> str:
        return r["source"]

    all_final = train + calib
    tok_by_source: dict[str, list[int]] = defaultdict(list)
    for r in all_final:
        tok_by_source[src_key(r)].append(lens[r["row_hash"]])
    manifest = {
        "schema_version": 2,
        "timestamp_utc": dedup_report["timestamp_utc"],
        "elapsed_seconds": round(time.time() - t0, 1),
        "scale": scale,
        "student_tokenizer": {"model": STUDENT_MODEL, "revision": STUDENT_REVISION,
                              "render": "apply_chat_template(enable_thinking=False)"},
        "total_rows": len(all_final),
        "splits": {name: {"rows": len(rows), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                   for name, rows, p in (("train", train, train_path), ("calib", calib, calib_path))},
        "rows_by_source_group": dict(Counter(s.split(":")[0] if not s.startswith("nebius") else "nebius_synthetic"
                                             for s in map(src_key, all_final))),
        "rows_by_source": dict(Counter(map(src_key, all_final))),
        "rows_by_domain": dict(Counter(r["domain"] for r in all_final)),
        "rows_by_generator": dict(Counter(r["generator_model"] for r in all_final)),
        "token_length": {"all": length_stats([lens[r["row_hash"]] for r in all_final]),
                         "by_source": {k: length_stats(v) for k, v in sorted(tok_by_source.items())}},
        "nebius": {"totals": receipt["totals"], "cap_usd": args.nebius_cap_usd,
                   "receipt": "results/data/nebius_receipt.json"},
        "dedup": {"report": "results/data/dedup_report.json",
                  "removed_contaminated": audit["counts"]["removed_contaminated"],
                  "contamination_by_eval_source": audit["contamination_by_eval_source"],
                  "final_exact_overlaps": final_exact, "final_ngram13_overlaps": final_ngram,
                  "final_jaccard_overlaps": final_jacc},
        "hf": None,
    }
    if scale >= 1:
        (RESULTS_DIR / "dedup_report.json").write_text(json.dumps(dedup_report, indent=2, ensure_ascii=False) + "\n")
        (RESULTS_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    else:
        (out / "dedup_report.json").write_text(json.dumps(dedup_report, indent=2, ensure_ascii=False) + "\n")
        (out / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    if args.push_hf:
        if scale < 1:
            raise ValueError("--push-hf is only allowed for the full corpus (--scale 1)")
        manifest["hf"] = push_private(args.push_hf, out, manifest, hf_token or "")
        (RESULTS_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the contamination-audited FHE distillation corpus.")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Fraction of full-mode targets (1.0 = ~91k rows before filtering; 0.002 = smoke)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Staging dir outside git")
    p.add_argument("--calib-rows", type=int, default=2000)
    p.add_argument("--nebius-cap-usd", type=float, default=42.0, help="Hard spend cap (list-price upper bound)")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--seed", type=int, default=TRAIN_SEED)
    p.add_argument("--fresh-eval", type=Path, default=DEFAULT_FRESH_EVAL)
    p.add_argument("--eval-cache-dir", type=Path, default=DEFAULT_EVAL_CACHE)
    p.add_argument("--push-hf", type=str, default=None, help="Private HF dataset repo id")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = run_pipeline(parse_args(argv))
    print(json.dumps({k: manifest[k] for k in ("total_rows", "rows_by_source_group", "nebius", "dedup", "hf")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
