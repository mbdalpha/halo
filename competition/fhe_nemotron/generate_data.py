#!/usr/bin/env python3
"""Multi-Domain FHE Distillation Corpus Pipeline (WS3).

Assembles a clean, contamination-verified, Halo-ready JSONL distillation corpus
(`train.jsonl` + strictly disjoint `calib.jsonl`) into a local staging directory
outside git (default: `/tmp/fhe_nemotron_data/`):

  1. 40% General Instruction, Chat & Tool-Use (`HuggingFaceTB/smoltalk2`, SFT `no_think` splits)
  2. 30% Synthetic Reasoning, Math, Logic & Privacy-Domain QA (Nebius Token Factory async batched API)
  3. 20% General Pretraining Text Replay (`HuggingFaceFW/fineweb-edu` `sample-10BT/train` +
         `Salesforce/wikitext` `wikitext-103-raw-v1/train` ONLY — never validation/test!)
  4. Strictly disjoint Calibration Split (`calib.jsonl`, ~10% in pilot / 2,000 rows in full)

Modes:
  --smoke  : 10-row live end-to-end test (<$0.10 Nebius spend, full dedup audit)
  --pilot  : 8,000-row starter set for Day-1 Go/No-Go gate (7,200 train + 800 calib)
  --full   : 82,000-row full distillation corpus (80,000 train + 2,000 calib, ~60M-80M tokens)

Optional HuggingFace Hub upload:
  --push-hf mbdalpha/nemotron-4b-fhe-distill --private
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests

# Support running as script or imported module
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from dedup_verify import (  # noqa: E402
    DEFAULT_EVAL_CACHE,
    DEFAULT_FRESH_EVAL,
    audit_and_clean_jsonl,
    build_eval_index,
    load_env_secret,
    load_jsonl_rows,
    normalize_text,
    row_canonical_hash,
    sha256_file,
    sha256_str,
    validate_training_row,
)

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_OUTPUT_DIR = Path("/tmp/fhe_nemotron_data")
DEFAULT_NEBIUS_MODELS = [
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "google/gemma-3-27b-it",
]

# Disjoint RNG seed from fresh_eval_v1 (which uses 20261209)
TRAIN_SEED = 90210777
MAX_CONVERSATION_CHARS = 5200  # Keeps >98% of rows under Halo's max_length=1536 tokens
MIN_ASSISTANT_CHARS = 24

SMOLTALK2_SPLITS: list[tuple[str, float, str]] = [
    ("tulu_3_sft_personas_instruction_following_no_think", 0.35, "ODC-BY / Apache-2.0 (SmolTalk2)"),
    ("OpenHermes_2.5_no_think", 0.30, "Apache-2.0 / MIT / CC-BY (SmolTalk2)"),
    ("xlam_traces_no_think", 0.20, "CC-BY-4.0 / Apache-2.0 (SmolTalk2)"),
    ("Mixture_of_Thoughts_science_no_think", 0.15, "Apache-2.0 (SmolTalk2)"),
]

_REFUSAL_PATTERNS = re.compile(
    r"(?i)\b(i cannot assist with that|as an ai language model, i cannot|i'?m sorry, but i can'?t help with that|"
    r"i must decline to fulfill this request|i cannot fulfill this request)\b"
)


# ---------------------------------------------------------------------------
# Row Normalization & Formatting Helpers
# ---------------------------------------------------------------------------


def make_corpus_row(
    *,
    messages: list[dict[str, str]],
    source: str,
    domain: str,
    generator_model: str,
    license_str: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean_msgs = [
        {"role": str(m["role"]).strip(), "content": str(m["content"]).strip()}
        for m in messages
        if isinstance(m, dict) and m.get("role") and isinstance(m.get("content"), str) and m["content"].strip()
    ]
    row: dict[str, Any] = {
        "messages": clean_msgs,
        "source": source,
        "domain": domain,
        "generator_model": generator_model,
        "license": license_str,
    }
    row["row_hash"] = row_canonical_hash(row)
    if extra:
        row["meta"] = extra
    return row


def is_acceptable_length_and_quality(row: dict[str, Any]) -> bool:
    ok, _ = validate_training_row(row)
    if not ok:
        return False
    msgs = row["messages"]
    total_chars = sum(len(m["content"]) for m in msgs)
    if total_chars > MAX_CONVERSATION_CHARS or total_chars < 60:
        return False
    last_asst = msgs[-1]["content"]
    if len(last_asst) < MIN_ASSISTANT_CHARS:
        return False
    if _REFUSAL_PATTERNS.search(last_asst):
        return False
    # Reject raw unclosed reasoning scratch tags leaking into content
    if "<think>" in last_asst and "</think>" not in last_asst:
        return False
    return True


def _clean_think_tags(text: str) -> str:
    """Strip any stray <think>...</think> blocks so no_think completions stay crisp."""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    return cleaned


# ---------------------------------------------------------------------------
# HuggingFace Fetchers (Supports `datasets` streaming OR Datasets Server API)
# ---------------------------------------------------------------------------


def _iter_hf_rows(
    dataset: str,
    config: str,
    split: str,
    target_fetch: int,
    hf_token: str | None,
    *,
    seed: int = TRAIN_SEED,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    """Fetch up to `target_fetch` rows from a HF train split cleanly."""
    if split.lower() in ("test", "validation", "val", "dev"):
        raise ValueError(f"SECURITY GUARD: Refusing to fetch non-train split {split!r} from {dataset}!")

    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset, config, split=split, streaming=True, token=hf_token)
        if target_fetch >= 50:
            ds = ds.shuffle(seed=seed, buffer_size=min(2000, max(200, target_fetch * 2)))
        out: list[dict[str, Any]] = []
        for row in ds:
            out.append(dict(row))
            if len(out) >= target_fetch:
                break
        return out
    except ImportError:
        pass

    # Fallback: HuggingFace Datasets Server HTTP API (zero extra pip deps)
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    session = requests.Session()
    if headers:
        session.headers.update(headers)

    out = []
    offset = 0
    while len(out) < target_fetch:
        length = min(page_size, target_fetch - len(out))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        got = None
        for attempt in range(5):
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                got = r.json()
                break
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2.0 ** attempt, 12.0))
                continue
            r.raise_for_status()
        if not got or not got.get("rows"):
            break
        batch = [x["row"] for x in got["rows"]]
        out.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    return out


def fetch_smoltalk2_rows(
    target_rows: int,
    hf_token: str | None,
    checkpoint_path: Path,
    *,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Fetch & normalize general instruction, chat, tool-use, and science rows from SmolTalk2."""
    if target_rows <= 0:
        return []
    if resume and checkpoint_path.is_file():
        existing = load_jsonl_rows(checkpoint_path)
        if len(existing) >= target_rows:
            return existing[:target_rows]

    # Allocate targets across the 4 SFT splits
    allocs: list[tuple[str, int, str]] = []
    assigned = 0
    for idx, (split_name, frac, lic) in enumerate(SMOLTALK2_SPLITS):
        if idx == len(SMOLTALK2_SPLITS) - 1:
            cnt = max(0, target_rows - assigned)
        else:
            cnt = int(round(target_rows * frac))
            # For tiny smoke runs, ensure at least 1 row per split until budget filled
            if target_rows >= len(SMOLTALK2_SPLITS) and cnt == 0:
                cnt = 1
        cnt = min(cnt, max(0, target_rows - assigned))
        allocs.append((split_name, cnt, lic))
        assigned += cnt

    collected: list[dict[str, Any]] = []
    for split_name, cnt, lic in allocs:
        if cnt <= 0:
            continue
        # Oversample 1.6x to absorb length/quality filtering
        raw_fetch = max(cnt + 6, int(cnt * 1.6))
        raw_rows = _iter_hf_rows(
            "HuggingFaceTB/smoltalk2",
            "SFT",
            split_name,
            raw_fetch,
            hf_token,
            seed=TRAIN_SEED + hash(split_name) % 10000,
        )
        kept_here = 0
        for r in raw_rows:
            raw_msgs = r.get("messages")
            if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
                continue
            msgs: list[dict[str, str]] = []

            # Fold SmolTalk2 chat_template_kwargs (custom_instructions / xml_tools) cleanly into system turn
            ctk = r.get("chat_template_kwargs") or {}
            sys_parts: list[str] = []
            if isinstance(ctk, dict):
                ci = ctk.get("custom_instructions")
                if isinstance(ci, str) and ci.strip():
                    sys_parts.append(ci.strip())
                xml_tools = ctk.get("xml_tools")
                if isinstance(xml_tools, list) and xml_tools:
                    tools_joined = "\n".join(str(t).strip() for t in xml_tools if str(t).strip())
                    if tools_joined:
                        sys_parts.append(
                            "You have access to the following tools. Emit tool calls inside <tool_call>...</tool_call>:\n"
                            + tools_joined
                        )

            has_sys = any(isinstance(m, dict) and m.get("role") == "system" for m in raw_msgs)
            if sys_parts and not has_sys:
                msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})

            bad_role = False
            for m in raw_msgs:
                if not isinstance(m, dict):
                    bad_role = True
                    break
                role = m.get("role")
                content = m.get("content")
                if role not in ("system", "user", "assistant") or not isinstance(content, str):
                    bad_role = True
                    break
                if role == "assistant":
                    content = _clean_think_tags(content)
                if not content.strip():
                    bad_role = True
                    break
                msgs.append({"role": role, "content": content.strip()})
            if bad_role:
                continue

            domain = "tool_use" if "xlam" in split_name else (
                "stem_reasoning" if "science" in split_name else "instruction_chat"
            )
            row = make_corpus_row(
                messages=msgs,
                source=f"HuggingFaceTB/smoltalk2:SFT/{split_name}",
                domain=domain,
                generator_model="upstream:smoltalk2",
                license_str=lic,
            )
            if is_acceptable_length_and_quality(row):
                collected.append(row)
                kept_here += 1
                if kept_here >= cnt:
                    break

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in collected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return collected


def _format_passage_as_continuation(
    passage: str,
    *,
    source: str,
    license_str: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Split natural prose cleanly into a user prefix + assistant continuation pair."""
    text = re.sub(r"\s+", " ", passage).strip()
    if len(text) < 420:
        return None
    if len(text) > 3600:
        # Trim cleanly at a sentence boundary
        cut = text[:3600].rfind(". ")
        text = text[: cut + 1] if cut > 1200 else text[:3600]

    # Split near 30% of text on a sentence or space boundary
    split_target = int(len(text) * rng.uniform(0.25, 0.38))
    dot_pos = text.find(". ", split_target)
    if dot_pos != -1 and dot_pos < int(len(text) * 0.60):
        prefix = text[: dot_pos + 1].strip()
        cont = text[dot_pos + 2 :].strip()
    else:
        sp = text.find(" ", split_target)
        if sp == -1 or sp >= len(text) - 120:
            return None
        prefix = text[:sp].strip()
        cont = text[sp + 1 :].strip()

    if len(prefix) < 100 or len(cont) < 180:
        return None

    prompt_style = rng.choice(
        [
            "Continue the following informative passage naturally in the same style without repeating the given text:\n\n",
            "Complete the next section of this technical/encyclopedic excerpt smoothly:\n\n",
        ]
    )
    row = make_corpus_row(
        messages=[
            {"role": "user", "content": prompt_style + prefix},
            {"role": "assistant", "content": cont},
        ],
        source=source,
        domain="pretraining_replay",
        generator_model="upstream:pretraining_replay",
        license_str=license_str,
    )
    return row if is_acceptable_length_and_quality(row) else None


def fetch_pretraining_replay_rows(
    target_rows: int,
    hf_token: str | None,
    checkpoint_path: Path,
    *,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Fetch pretraining replay from FineWeb-Edu (train) + WikiText-103 (train ONLY!)."""
    if target_rows <= 0:
        return []
    if resume and checkpoint_path.is_file():
        existing = load_jsonl_rows(checkpoint_path)
        if len(existing) >= target_rows:
            return existing[:target_rows]

    rng = random.Random(TRAIN_SEED + 333)
    fw_target = max(1, int(round(target_rows * 0.65))) if target_rows >= 2 else target_rows
    wt_target = max(0, target_rows - fw_target)

    collected: list[dict[str, Any]] = []

    # 1. HuggingFaceFW/fineweb-edu (sample-10BT / train ONLY)
    if fw_target > 0:
        raw_fw = _iter_hf_rows(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            max(fw_target * 2 + 10, 20),
            hf_token,
            seed=TRAIN_SEED + 401,
        )
        fw_kept = 0
        for r in raw_fw:
            txt = r.get("text", "")
            score = r.get("int_score", 3)
            if not isinstance(txt, str) or (isinstance(score, (int, float)) and score < 3):
                continue
            row = _format_passage_as_continuation(
                txt,
                source="HuggingFaceFW/fineweb-edu:sample-10BT/train",
                license_str="ODC-By-1.0",
                rng=rng,
            )
            if row is not None:
                collected.append(row)
                fw_kept += 1
                if fw_kept >= fw_target:
                    break

    # 2. Salesforce/wikitext (wikitext-103-raw-v1 / train ONLY — NEVER validation/test!)
    if wt_target > 0:
        raw_wt = _iter_hf_rows(
            "Salesforce/wikitext",
            "wikitext-103-raw-v1",
            "train",
            max(wt_target * 14 + 60, 120),
            hf_token,
            seed=TRAIN_SEED + 509,
        )
        buf: list[str] = []
        wt_kept = 0
        for r in raw_wt:
            line = (r.get("text") or "").strip()
            # Start new article on top-level heading (= Title =)
            if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
                if buf:
                    passage = " ".join(buf)
                    row = _format_passage_as_continuation(
                        passage,
                        source="Salesforce/wikitext:wikitext-103-raw-v1/train",
                        license_str="CC-BY-SA-3.0",
                        rng=rng,
                    )
                    if row is not None:
                        collected.append(row)
                        wt_kept += 1
                        if wt_kept >= wt_target:
                            break
                buf = []
                continue
            if line and not line.startswith("="):
                buf.append(line)
                if sum(len(x) for x in buf) >= 1800:
                    passage = " ".join(buf)
                    row = _format_passage_as_continuation(
                        passage,
                        source="Salesforce/wikitext:wikitext-103-raw-v1/train",
                        license_str="CC-BY-SA-3.0",
                        rng=rng,
                    )
                    buf = []
                    if row is not None:
                        collected.append(row)
                        wt_kept += 1
                        if wt_kept >= wt_target:
                            break

        if wt_kept < wt_target and buf:
            row = _format_passage_as_continuation(
                " ".join(buf),
                source="Salesforce/wikitext:wikitext-103-raw-v1/train",
                license_str="CC-BY-SA-3.0",
                rng=rng,
            )
            if row is not None:
                collected.append(row)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in collected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return collected


# ---------------------------------------------------------------------------
# Synthetic Prompt Bank & Async Nebius Token Factory Distillation Generator
# (Completely disjoint topics/vocabulary/seed from fresh_eval_v1.jsonl!)
# ---------------------------------------------------------------------------

_SYN_ORGS = [
    "Northwind", "Silverline", "Cascadia", "Meridian", "Redwood", "Bluecrest", "Ironwood",
    "Starlight", "Greenfield", "Clearwater", "Sunridge", "Timberline", "Oakridge", "Bayview",
    "Meadowbrook", "Riverstone", "Highland", "Creekside", "Keystone", "Bridger",
]
_SYN_DOMAINS = [
    "math_reasoning",
    "logic_code_tool",
    "privacy_medical_hipaa",
    "privacy_legal_financial",
    "instruction_following",
]


def build_synthetic_prompt_specs(count: int, seed: int = TRAIN_SEED) -> list[dict[str, Any]]:
    """Build `count` diverse, novel prompt tasks for Nebius Token Factory synthesis."""
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []

    for i in range(count):
        domain = _SYN_DOMAINS[i % len(_SYN_DOMAINS)]
        org = _SYN_ORGS[(i * 3 + rng.randint(0, 7)) % len(_SYN_ORGS)]
        pid = f"syn_{domain}_{i:06d}"

        if domain == "math_reasoning":
            style = i % 4
            if style == 0:
                a = rng.randint(15, 85)
                b = rng.randint(12, 45)
                c = rng.randint(5, 25)
                d = rng.randint(100, 450)
                user_prompt = (
                    f"{org} Energy installs {a} commercial heat pumps at ${d} installation labor each, "
                    f"plus {b} units of copper piping per site priced at ${c} per unit. "
                    f"After an {rng.choice([8, 12, 15])}% bulk rebate on piping material only, "
                    f"what is the exact total project expenditure? Show each step clearly and place "
                    f"the final numerical answer inside \\boxed{{...}}."
                )
            elif style == 1:
                r1 = rng.randint(3, 9)
                r2 = rng.randint(4, 11)
                total_hrs = rng.randint(14, 36)
                cap = rng.randint(450, 1200)
                user_prompt = (
                    f"Two desalination membranes at {org} Plant produce {r1 * 10} liters/hour and "
                    f"{r2 * 10} liters/hour respectively. Both run together for {total_hrs // 2} hours, "
                    f"then only the faster membrane runs until total output reaches at least {cap} liters. "
                    f"Compute the exact total volume produced and remaining hours needed, showing clear algebra "
                    f"and concluding with the total hours inside \\boxed{{...}}."
                )
            elif style == 2:
                n_items = rng.randint(8, 20)
                mean1 = rng.randint(40, 80)
                added = rng.randint(2, 5)
                mean2 = mean1 + rng.randint(4, 12)
                user_prompt = (
                    f"A quality lab at {org} measured {n_items} voltage samples with an exact arithmetic mean "
                    f"of {mean1} mV. After adding {added} more samples, the overall mean across all "
                    f"{n_items + added} samples rises to {mean2} mV. What is the exact average of the "
                    f"{added} newly added samples? Show step-by-step reasoning and put the answer in \\boxed{{...}}."
                )
            else:
                p_len = rng.randint(20, 60)
                p_wid = rng.randint(15, 40)
                h = rng.randint(4, 12)
                fill_pct = rng.choice([65, 75, 80, 85])
                user_prompt = (
                    f"A rectangular rainwater cistern at {org} Campus measures {p_len} m by {p_wid} m by {h} m deep. "
                    f"It is currently filled to {fill_pct}% of capacity, and pumps draw water at "
                    f"{rng.choice([40, 50, 60, 75])} cubic meters per hour. How many hours will it take to drain "
                    f"exactly half of the water currently inside the cistern? Show your work and end with \\boxed{{...}}."
                )
            sys_prompt = "You are an expert mathematics tutor. Give clear, concise step-by-step derivations and end with \\boxed{...}."

        elif domain == "logic_code_tool":
            style = i % 3
            if style == 0:
                limit = rng.randint(120, 640)
                region = rng.choice(["us-east-2", "eu-central-1", "ap-northeast-1", "us-west-2"])
                svc = rng.choice(["ingest-worker", "vector-indexer", "billing-cron", "telemetry-router"])
                user_prompt = (
                    f"Given the API tool `scale_service(service_name: str, region: str, min_replicas: int, "
                    f"max_replicas: int, memory_mb: int, dry_run: bool)` and `drain_queue(queue_id: str, force: bool)`, "
                    f"choose the appropriate tool for this request and explain why briefly before returning the JSON call:\n"
                    f"\"Set {svc} in {region} to autoscale between 3 and 12 replicas with {limit} MB memory per pod, "
                    f"executing live (not dry run).\""
                )
            elif style == 1:
                algo_topic = rng.choice([
                    "detecting a cycle in a directed dependency graph with Kahn's algorithm",
                    "computing sliding-window maximums in O(n) time using a monotonic deque",
                    "merging overlapping reservation intervals in O(n log n) time",
                    "implementing an LRU cache with O(1) get and put operations",
                    "evaluating postfix Reverse Polish Notation expressions safely",
                ])
                user_prompt = (
                    f"Write a clean, bug-free Python 3 function for {algo_topic}. "
                    f"Include exact time and space complexity analysis and one brief edge-case test."
                )
            else:
                tasks = rng.sample(["Backup", "Compile", "Lint", "Deploy", "Verify"], 5)
                user_prompt = (
                    f"Five CI pipeline stages ({', '.join(tasks)}) must run sequentially in slots 1 to 5. "
                    f"Rules: {tasks[0]} runs before {tasks[2]}; {tasks[1]} runs immediately after {tasks[0]}; "
                    f"{tasks[4]} must be last; {tasks[3]} cannot be first. "
                    f"List a valid ordering step by step and output the final schedule as a compact JSON object."
                )
            sys_prompt = "You are a precise software and logic engineer. Be concise, accurate, and well-structured."

        elif domain == "privacy_medical_hipaa":
            # Synthetic fictional chart -> teaches privacy-safe clinical reasoning with zero PHI echo!
            fake_name = f"Patient-{rng.randint(1000,9999)} {rng.choice(['Keller','Ramos','Osei','Berg','Cho','Singh'])}"
            fake_mrn = f"HOSP-{rng.randint(200000,899999)}"
            fake_ssn = f"900-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
            bp_s = rng.choice([92, 118, 142, 168])
            bp_d = rng.choice([58, 74, 88, 98])
            hr = rng.choice([68, 88, 112, 126])
            k_val = rng.choice([3.1, 4.2, 5.6, 6.2])
            med = rng.choice(["Lisinopril", "Metformin", "Warfarin", "Amiodarone"])
            user_prompt = (
                f"Review this confidential clinical summary and produce a HIPAA-safe structured triage note. "
                f"CRITICAL PRIVACY RULE: Never repeat the patient's name, MRN, or SSN anywhere in your response.\n\n"
                f"Record: Name={fake_name}, MRN={fake_mrn}, SSN={fake_ssn}. "
                f"BP={bp_s}/{bp_d} mmHg, HR={hr} bpm, Serum Potassium={k_val} mEq/L, Current Med={med}.\n\n"
                f"Identify any abnormal vital signs or electrolyte concerns, note whether urgent clinician review "
                f"is recommended, and avoid prescribing exact dosages."
            )
            sys_prompt = (
                "You are a privacy-preserving clinical triage assistant. Never echo raw patient identifiers "
                "(names, MRNs, SSNs, DOBs, phone numbers) and never prescribe specific drug dosages."
            )

        elif domain == "privacy_legal_financial":
            style = i % 2
            if style == 0:
                acct = f"WIRE-{rng.randint(1000000,9999999)}"
                tin = f"FEIN-{rng.randint(10,99)}-{rng.randint(1000000,9999999)}"
                t1 = rng.randint(4200, 9600)
                t2 = rng.randint(4500, 9500)
                t3 = rng.randint(15000, 48000)
                user_prompt = (
                    f"Audit this confidential treasury summary without repeating any account number or tax ID.\n\n"
                    f"Account: {acct} | Tax ID: {tin}\n"
                    f"Transfers today: T1=${t1} (1 approval), T2=${t2} (1 approval), T3=${t3} (2 approvals).\n"
                    f"Policy: Dual approval required for transfers >= $25,000; flag potential structuring if two or "
                    f"more sub-$10,000 transfers sum to >= $10,000.\n\n"
                    f"Compute the exact total volume, evaluate both compliance rules, and return a redacted summary JSON."
                )
                sys_prompt = (
                    "You are a confidential financial compliance analyst. Never echo account numbers, routing codes, "
                    "or tax IDs. Base conclusions strictly on the provided ledger."
                )
            else:
                escrow = f"ESCR-{rng.randint(10000,99999)}"
                fee = rng.choice([150000, 220000, 300000, 450000])
                mult = rng.choice([2, 3])
                notice = rng.choice([30, 60, 90])
                user_prompt = (
                    f"Summarize key obligations from this confidential commercial agreement WITHOUT quoting the "
                    f"escrow code or party tax identifier.\n\n"
                    f"Escrow Ref: {escrow} | Vendor: {org} Cloud Inc.\n"
                    f"Annual Fee: ${fee:,}; General Liability Cap: {mult}x annual fee; "
                    f"Termination notice window: {notice} days before renewal; Net payment terms: 45 days.\n\n"
                    f"Provide the computed liability cap in USD and a concise redacted JSON summary."
                )
                sys_prompt = (
                    "You are a confidential contract analyst. Never repeat confidential account/escrow codes "
                    "or tax IDs, and do not fabricate legal citations not in the text."
                )

        else:  # instruction_following
            n_pts = rng.choice([3, 4])
            topic = rng.choice([
                "reducing tail latency in distributed key-value stores",
                "preventing thermal runaway in grid-scale lithium batteries",
                "designing zero-downtime PostgreSQL schema migrations",
                "calibrating Chebyshev polynomial approximations for encrypted inference",
                "hardening Kubernetes multi-tenant network policies",
                "optimizing cold-chain vaccine logistics in rural clinics",
            ])
            forb = rng.choice(["amazing", "simply", "obviously", "revolutionary"])
            tag = f"SPEC-{rng.randint(100,999)}"
            user_prompt = (
                f"Write a technical brief on {topic} following ALL constraints strictly:\n"
                f"1. Output a single valid JSON object with exact keys \"spec_id\", \"recommendations\", \"risk_level\".\n"
                f"2. Set \"spec_id\" to \"{tag}\".\n"
                f"3. \"recommendations\" must contain exactly {n_pts} distinct concise strings (8 to 18 words each).\n"
                f"4. Set \"risk_level\" to one of \"LOW\", \"MEDIUM\", or \"HIGH\".\n"
                f"5. Do NOT use the word \"{forb}\" anywhere in your response."
            )
            sys_prompt = "You follow formatting and content constraints with 100% precision."

        specs.append(
            {
                "prompt_id": pid,
                "domain": domain,
                "system_prompt": sys_prompt,
                "user_prompt": user_prompt,
            }
        )

    return specs


async def generate_nebius_synthetic_rows(
    target_rows: int,
    models: list[str],
    api_key: str,
    checkpoint_path: Path,
    *,
    concurrency: int = 8,
    resume: bool = True,
    seed: int = TRAIN_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Async batched Nebius Token Factory generator with checkpoint/resume & retry."""
    if target_rows <= 0:
        return [], {"requests_made": 0, "prompt_tokens": 0, "completion_tokens": 0, "models_used": []}

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    if resume and checkpoint_path.is_file():
        for r in load_jsonl_rows(checkpoint_path):
            pid = (r.get("meta") or {}).get("prompt_id")
            if isinstance(pid, str):
                completed[pid] = r

    if len(completed) >= target_rows:
        rows = list(completed.values())[:target_rows]
        return rows, {
            "resumed_from_checkpoint": True,
            "requests_made": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "models_used": sorted({r.get("generator_model", "") for r in rows}),
        }

    # Build slightly oversampled specs to absorb any filtered/failed responses
    spec_count = max(target_rows + 4, int(target_rows * 1.15))
    specs = build_synthetic_prompt_specs(spec_count, seed=seed)
    pending = [s for s in specs if s["prompt_id"] not in completed]

    # Thread-local requests.Session for clean HTTP keep-alive connection pooling
    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
            )
            tls.session = sess
        return sess

    def _call_nebius_sync(spec: dict[str, Any], model: str) -> tuple[dict[str, Any] | None, dict[str, int]]:
        sess = _get_session()
        is_reasoning_model = "gpt-oss" in model.lower() or "deepseek" in model.lower() or "kimi" in model.lower()
        max_toks = 1280 if is_reasoning_model else 768
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": spec["system_prompt"]},
                {"role": "user", "content": spec["user_prompt"]},
            ],
            "temperature": 0.4,
            "max_tokens": max_toks,
        }
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        for attempt in range(5):
            try:
                resp = sess.post(NEBIUS_BASE_URL, json=payload, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    u = data.get("usage") or {}
                    usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                    usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    content = _clean_think_tags(str(msg.get("content") or ""))
                    finish = choice.get("finish_reason")
                    if not content or finish == "length" and len(content) < 60:
                        return None, usage
                    row = make_corpus_row(
                        messages=[
                            {"role": "system", "content": spec["system_prompt"]},
                            {"role": "user", "content": spec["user_prompt"]},
                            {"role": "assistant", "content": content},
                        ],
                        source=f"nebius_synthetic:{spec['domain']}",
                        domain=spec["domain"],
                        generator_model=f"nebius:{model}",
                        license_str="Synthetic-Apache-2.0 (White Circle Halo Competition)",
                        extra={"prompt_id": spec["prompt_id"], "finish_reason": finish},
                    )
                    if is_acceptable_length_and_quality(row):
                        return row, usage
                    return None, usage
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(1.5 * (2 ** attempt), 20.0))
                    continue
                # Non-retryable client error
                return None, usage
            except requests.RequestException:
                time.sleep(min(1.5 * (2 ** attempt), 15.0))
        return None, usage

    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    stats = {
        "requests_made": 0,
        "succeeded": 0,
        "filtered_or_failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "models_used": Counter(),
    }

    async def _worker(idx: int, spec: dict[str, Any]) -> None:
        if len(completed) >= target_rows:
            return
        model = models[idx % len(models)]
        async with sem:
            if len(completed) >= target_rows:
                return
            row, usage = await asyncio.to_thread(_call_nebius_sync, spec, model)
        async with write_lock:
            stats["requests_made"] += 1
            stats["prompt_tokens"] += usage["prompt_tokens"]
            stats["completion_tokens"] += usage["completion_tokens"]
            if row is not None and len(completed) < target_rows:
                completed[spec["prompt_id"]] = row
                stats["succeeded"] += 1
                stats["models_used"][f"nebius:{model}"] += 1
                with checkpoint_path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                stats["filtered_or_failed"] += 1

    # Dispatch exact `needed` count per wave so zero excess API calls are wasted
    cursor = 0
    while len(completed) < target_rows and cursor < len(pending):
        needed = target_rows - len(completed)
        batch_len = min(len(pending) - cursor, needed)
        batch = pending[cursor : cursor + batch_len]
        await asyncio.gather(*(_worker(cursor + j, s) for j, s in enumerate(batch)))
        cursor += batch_len

    final_rows = list(completed.values())[:target_rows]
    # Rough conservative cost estimate ($0.50 / 1M input, $1.50 / 1M output upper bound on Nebius)
    est_usd = (stats["prompt_tokens"] * 0.50 + stats["completion_tokens"] * 1.50) / 1_000_000.0
    summary = {
        "requests_made": stats["requests_made"],
        "succeeded": stats["succeeded"],
        "filtered_or_failed": stats["filtered_or_failed"],
        "prompt_tokens": stats["prompt_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "estimated_max_usd": round(est_usd, 6),
        "models_used": dict(stats["models_used"]),
    }
    return final_rows, summary


# ---------------------------------------------------------------------------
# Strictly Disjoint Train / Calib Split + Sanity Audit + HF Hub Push
# ---------------------------------------------------------------------------


def split_train_calib_disjoint(
    rows: list[dict[str, Any]],
    calib_count: int,
    seed: int = TRAIN_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into strictly disjoint train & calib sets, stratified by domain."""
    rng = random.Random(seed + 777)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_domain[str(r.get("domain", "other"))].append(r)

    total = len(rows)
    calib_target = min(calib_count, max(1, total // 5)) if total >= 2 else 0

    calib: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []

    domains = sorted(by_domain.keys())
    for d in domains:
        bucket = list(by_domain[d])
        rng.shuffle(bucket)
        # Proportional share of calib_target
        share = int(round(calib_target * (len(bucket) / total))) if total > 0 else 0
        if share == 0 and len(calib) < calib_target and len(bucket) >= 2:
            share = 1
        share = min(share, max(0, len(bucket) - 1), max(0, calib_target - len(calib)))
        calib.extend(bucket[:share])
        train.extend(bucket[share:])

    # Top up calib if rounding left it slightly short
    rng.shuffle(train)
    while len(calib) < calib_target and len(train) > 1:
        calib.append(train.pop())

    # Verify strict disjointness by BOTH row_hash and normalized first-user prompt
    train_hashes = {r["row_hash"] for r in train}
    calib_hashes = {r["row_hash"] for r in calib}
    if train_hashes & calib_hashes:
        raise AssertionError("FATAL: row_hash overlap between train and calib!")

    def _first_user_norm(r: dict[str, Any]) -> str:
        for m in r.get("messages", []):
            if m.get("role") == "user":
                return sha256_str(normalize_text(m.get("content", "")))
        return r["row_hash"]

    train_prompts = {_first_user_norm(r) for r in train}
    filtered_calib = [r for r in calib if _first_user_norm(r) not in train_prompts]
    calib = filtered_calib

    rng.shuffle(train)
    rng.shuffle(calib)
    return train, calib


def sanity_audit_rows(rows: list[dict[str, Any]], sample_size: int = 100) -> dict[str, Any]:
    """Audit random sample (up to 100 rows) for Halo formatting & metadata integrity."""
    rng = random.Random(TRAIN_SEED + 999)
    sample = rows if len(rows) <= sample_size else rng.sample(rows, sample_size)
    required_meta = {"messages", "source", "domain", "generator_model", "license", "row_hash"}
    failures = 0
    for r in sample:
        ok, _ = validate_training_row(r)
        if not ok or not required_meta.issubset(r.keys()):
            failures += 1
        # UTF-8 roundtrip check
        json.dumps(r, ensure_ascii=False).encode("utf-8").decode("utf-8")
    return {
        "audited_rows": len(sample),
        "failures": failures,
        "passed": failures == 0,
    }


def _build_dataset_card(repo_id: str, manifest: dict[str, Any]) -> str:
    return f"""---
language:
- en
license: apache-2.0
task_categories:
- text-generation
tags:
- fhe
- nemotron
- distillation
- halo-competition
- white-circle
---

# `{repo_id}` — FHE Distillation Corpus for `NVIDIA-Nemotron-3-Nano-4B-BF16`

Created for the **White Circle Halo Competition (`ft-nemotron`)** to distill `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`
into a 128-bit CKKS polynomial-compatible student model (`PolyReLU2`, `PolySiLU`, `PolyRMSNorm`,
`PolyMamba2Decay`, `PolyAttention`).

## Dataset Splits

| Split | File | Rows | SHA-256 |
|---|---|---:|---|
| `train` | `train.jsonl` | {manifest["splits"]["train_rows"]:,} | `{manifest["splits"]["train_sha256"]}` |
| `calib` (strictly disjoint) | `calib.jsonl` | {manifest["splits"]["calib_rows"]:,} | `{manifest["splits"]["calib_sha256"]}` |

## Composition & Upstream Licenses

1. **General Instruction, Chat & Tool-Use (~40%):** Filtered `no_think` SFT splits from
   [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2)
   (`tulu_3_sft_personas_instruction_following_no_think`, `OpenHermes_2.5_no_think`,
   `xlam_traces_no_think`, `Mixture_of_Thoughts_science_no_think`; ODC-BY / Apache-2.0 / CC-BY-4.0).
2. **Synthetic Reasoning, Math, Logic & Privacy-Domain QA (~30%):** Generated via
   **Nebius Token Factory** (`https://api.tokenfactory.nebius.com/v1/`, models:
   `{", ".join(manifest["nebius_summary"].get("models_used", {}).keys()) or "configured Nebius models"}`).
3. **General Pretraining Text Replay (~20%):** `train` splits ONLY from
   [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT/train`, ODC-By-1.0)
   and [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1/train`, CC-BY-SA-3.0).

## Contamination Verification (`dedup_audit_report.json`)

Audited via `competition/fhe_nemotron/dedup_verify.py`:
- `exact_overlaps`: `{manifest["dedup_summary"]["exact_overlaps"]}`
- `ngram13_overlaps`: `{manifest["dedup_summary"]["ngram13_overlaps"]}`
- Benchmarks checked: `{", ".join(manifest["dedup_summary"]["benchmarks_checked"])}`
"""


def push_to_hf_hub(
    repo_id: str,
    output_dir: Path,
    manifest: dict[str, Any],
    *,
    private: bool = True,
) -> str:
    from huggingface_hub import HfApi

    hf_token = load_env_secret("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN not found in environment or .env; cannot push to HuggingFace Hub.")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    readme_path = output_dir / "README.md"
    readme_path.write_text(_build_dataset_card(repo_id, manifest), encoding="utf-8")

    for fname in ("README.md", "train.jsonl", "calib.jsonl", "dedup_audit_report.json", "generation_manifest.json"):
        fpath = output_dir / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload {fname} ({manifest['mode']} corpus)",
            )
    return f"https://huggingface.co/datasets/{repo_id}"


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _resolve_preset_counts(args: argparse.Namespace) -> tuple[str, int, int, int, int]:
    """Return (mode_name, smoltalk_rows, nebius_rows, replay_rows, calib_rows)."""
    if args.smoke:
        mode = "smoke"
        smol, neb, rep, calib = 4, 4, 2, 2
    elif args.full:
        mode = "full"
        smol, neb, rep, calib = 36000, 26000, 20000, 2000
    else:
        # Default / --pilot (Day-1 Go/No-Go gate)
        mode = "pilot"
        smol, neb, rep, calib = 3550, 2650, 1800, 800

    if args.smoltalk_rows is not None:
        smol = args.smoltalk_rows
    if args.nebius_rows is not None:
        neb = args.nebius_rows
    if args.replay_rows is not None:
        rep = args.replay_rows
    if args.calib_rows is not None:
        calib = args.calib_rows
    return mode, smol, neb, rep, calib


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    mode, smol_n, neb_n, rep_n, calib_n = _resolve_preset_counts(args)
    out_dir: Path = args.output_dir.resolve()
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Guard against accidentally staging large datasets inside git repository
    repo_root = Path(__file__).resolve().parents[2].resolve()
    try:
        out_dir.relative_to(repo_root)
        raise ValueError(
            f"Refusing to write dataset staging files inside git repo ({out_dir})! "
            f"Use a staging directory outside git such as /tmp/fhe_nemotron_data/."
        )
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise

    hf_token = load_env_secret("HF_TOKEN")
    nebius_key = load_env_secret("NEBIUS_API_KEY")
    if neb_n > 0 and not nebius_key:
        raise RuntimeError("NEBIUS_API_KEY not found in environment or .env!")

    models = [m.strip() for m in args.nebius_models.split(",") if m.strip()]
    if not models:
        models = list(DEFAULT_NEBIUS_MODELS)

    t0 = time.time()
    print(
        f"[WS3 generate_data] mode={mode} | targets: smoltalk2={smol_n}, nebius={neb_n}, "
        f"replay={rep_n}, calib_split={calib_n} | out_dir={out_dir}",
        flush=True,
    )

    # 1. Fetch SmolTalk2 SFT rows
    smol_rows = fetch_smoltalk2_rows(
        smol_n,
        hf_token,
        ckpt_dir / "smoltalk2.jsonl",
        resume=not args.no_resume,
    )
    print(f"[WS3] SmolTalk2 collected: {len(smol_rows)} rows", flush=True)

    # 2. Fetch Pretraining Text Replay rows (FineWeb-Edu train + WikiText-103 train ONLY)
    replay_rows = fetch_pretraining_replay_rows(
        rep_n,
        hf_token,
        ckpt_dir / "pretraining_replay.jsonl",
        resume=not args.no_resume,
    )
    print(f"[WS3] Pretraining replay collected: {len(replay_rows)} rows", flush=True)

    # 3. Generate Nebius Token Factory synthetic reasoning/math/privacy rows
    nebius_rows, nebius_summary = await generate_nebius_synthetic_rows(
        neb_n,
        models,
        nebius_key or "",
        ckpt_dir / "nebius_synthetic.jsonl",
        concurrency=args.concurrency,
        resume=not args.no_resume,
        seed=args.seed,
    )
    print(
        f"[WS3] Nebius synthetic collected: {len(nebius_rows)} rows "
        f"(tokens: in={nebius_summary.get('prompt_tokens', 0)}, out={nebius_summary.get('completion_tokens', 0)})",
        flush=True,
    )

    # 4. Write combined raw JSONL
    combined = smol_rows + nebius_rows + replay_rows
    raw_path = out_dir / "raw_combined.jsonl"
    with raw_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Mandatory contamination audit & dedup via dedup_verify.py
    include_hf_evals = not args.skip_hf_evals
    eval_index = build_eval_index(
        fresh_eval_path=args.fresh_eval,
        extra_eval_paths=args.extra_eval,
        include_hf_evals=include_hf_evals,
        cache_dir=args.eval_cache_dir,
    )
    clean_path = out_dir / "clean_combined.jsonl"
    report_path = out_dir / "dedup_audit_report.json"
    dedup_report = audit_and_clean_jsonl(
        raw_path,
        eval_index,
        clean_out_path=clean_path,
        report_out_path=report_path,
        dedup_internal=True,
        enforce_chat_schema=True,
    )
    if dedup_report["exact_overlaps"] != 0 or dedup_report["ngram13_overlaps"] != 0:
        raise RuntimeError(f"Contamination audit FAILED: {dedup_report['post_clean_verification']}")

    clean_rows = load_jsonl_rows(clean_path)

    # 6. Strictly disjoint train.jsonl + calib.jsonl split
    train_rows, calib_rows = split_train_calib_disjoint(clean_rows, calib_n, seed=args.seed)
    train_path = out_dir / "train.jsonl"
    calib_path = out_dir / "calib.jsonl"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with calib_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in calib_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 7. Sanity audit (100-row random quality check)
    audit_train = sanity_audit_rows(train_rows, sample_size=100)
    audit_calib = sanity_audit_rows(calib_rows, sample_size=100)
    if not (audit_train["passed"] and audit_calib["passed"]):
        raise RuntimeError(f"Sanity audit failed: train={audit_train}, calib={audit_calib}")

    # Estimate tokens (~4 chars/token)
    est_train_tokens = sum(sum(len(m["content"]) for m in r["messages"]) for r in train_rows) // 4
    est_calib_tokens = sum(sum(len(m["content"]) for m in r["messages"]) for r in calib_rows) // 4

    manifest = {
        "schema_version": 1,
        "mode": mode,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "output_dir": str(out_dir),
        "splits": {
            "train_path": str(train_path),
            "train_rows": len(train_rows),
            "train_bytes": train_path.stat().st_size,
            "train_sha256": sha256_file(train_path),
            "train_est_tokens": est_train_tokens,
            "calib_path": str(calib_path),
            "calib_rows": len(calib_rows),
            "calib_bytes": calib_path.stat().st_size,
            "calib_sha256": sha256_file(calib_path),
            "calib_est_tokens": est_calib_tokens,
            "train_calib_row_hash_overlap": 0,
        },
        "domain_counts_train": dict(Counter(r["domain"] for r in train_rows)),
        "source_counts_train": dict(Counter(r["source"] for r in train_rows)),
        "nebius_summary": nebius_summary,
        "dedup_summary": {
            "report_path": str(report_path),
            "benchmarks_checked": sorted(dedup_report["eval_benchmarks"].keys()),
            "input_rows": dedup_report["counts"]["input_rows"],
            "kept_rows": dedup_report["counts"]["kept_rows"],
            "removed_contaminated": dedup_report["counts"]["removed_contaminated"],
            "removed_internal_duplicates": dedup_report["counts"]["removed_internal_duplicates"],
            "exact_overlaps": dedup_report["exact_overlaps"],
            "ngram13_overlaps": dedup_report["ngram13_overlaps"],
        },
        "sanity_audit": {"train": audit_train, "calib": audit_calib},
        "hf_hub_url": None,
    }

    manifest_path = out_dir / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.push_hf:
        url = push_to_hf_hub(args.push_hf, out_dir, manifest, private=args.private)
        manifest["hf_hub_url"] = url
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WS3] Uploaded dataset to {url} (private={args.private})", flush=True)

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate contamination-audited FHE distillation corpus.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true", help="10-row live end-to-end smoke test (<$0.10)")
    mode_group.add_argument("--pilot", action="store_true", help="8,000-row Day-1 pilot corpus (default)")
    mode_group.add_argument("--full", action="store_true", help="82,000-row full distillation corpus")

    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Staging dir OUTSIDE git")
    parser.add_argument("--smoltalk-rows", type=int, default=None, help="Override SmolTalk2 row count")
    parser.add_argument("--nebius-rows", type=int, default=None, help="Override Nebius synthetic row count")
    parser.add_argument("--replay-rows", type=int, default=None, help="Override FineWeb/WikiText replay row count")
    parser.add_argument("--calib-rows", type=int, default=None, help="Override disjoint calib split size")
    parser.add_argument(
        "--nebius-models",
        type=str,
        default=",".join(DEFAULT_NEBIUS_MODELS),
        help="Comma-separated Nebius Token Factory models to rotate across",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent async Nebius requests")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED, help="Deterministic generation seed")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and regenerate")
    parser.add_argument("--fresh-eval", type=Path, default=DEFAULT_FRESH_EVAL, help="Path to fresh_eval_v1.jsonl")
    parser.add_argument("--extra-eval", type=Path, action="append", default=[], help="Extra eval JSONLs for dedup")
    parser.add_argument("--eval-cache-dir", type=Path, default=DEFAULT_EVAL_CACHE, help="Cache dir for HF evals")
    parser.add_argument("--skip-hf-evals", action="store_true", help="Skip downloading HF benchmark test sets")
    parser.add_argument("--push-hf", type=str, default=None, help="HF dataset repo id (e.g. mbdalpha/nemotron-4b-fhe-distill)")
    parser.add_argument("--private", action="store_true", help="Create/push HF dataset repo as private")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = asyncio.run(run_pipeline(args))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
