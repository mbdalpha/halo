#!/usr/bin/env python3
"""Two-stage Nebius Token Factory synthesis with a hard USD spend cap (WS3).

Stage 1 (author): a cheap model writes batches of novel, self-contained user requests from a
combinatorial seed grid (category x subtopic x format x difficulty x setting). Stage 2 (teacher):
strong teachers answer each request. Every call is billed against a `SpendLedger` priced from the live
`/v1/models` list prices, so the cap holds across crashes and resumes (the ledger file is the receipt).

Rows land in append-only checkpoints, so a rerun resumes without paying twice.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

NEBIUS_API = "https://api.tokenfactory.nebius.com/v1"

AUTHOR_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
TEACHER_MODELS: list[tuple[str, float, dict[str, Any]]] = [
    # (model, share, extra request params)
    # Smoke run (2026-12-09): DeepSeek-V4.1-Flash spent ~1k hidden reasoning tokens per short answer, so it
    # was replaced by the Nemotron-3 Nano 30B, which is 4x cheaper and closest to the student's own style.
    ("nvidia/nemotron-3-super-120b-a12b", 0.35, {}),
    ("openai/gpt-oss-120b", 0.35, {"reasoning_effort": "low"}),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B", 0.30, {}),
]
PROMPTS_PER_AUTHOR_CALL = 8

# Category -> (target share of Nebius rows, subtopics, request formats, system prompt choices).
# A `None` system prompt means the row has no system turn (Nemotron's default chat).
TAXONOMY: dict[str, dict[str, Any]] = {
    "math_reasoning": {
        "share": 0.33,
        "subtopics": [
            "percentages and successive discounts", "ratios and proportions in recipes or mixtures",
            "rates, work and time with several workers", "distance, speed and relative motion",
            "simple and compound interest, loans and amortization", "unit conversion chains",
            "area, perimeter and volume of composite shapes", "coordinate geometry and slopes",
            "triangles, similarity and the Pythagorean theorem", "circles, arcs and sectors",
            "linear equations and systems with two or three unknowns", "quadratic equations and vertex form",
            "inequalities and optimization over integers", "arithmetic and geometric sequences and series",
            "counting principles, permutations and combinations", "elementary probability and expected value",
            "conditional probability and Bayes' rule", "descriptive statistics: mean, median, variance",
            "number theory: divisibility, gcd, lcm, remainders", "modular arithmetic and calendar cycles",
            "exponents, logarithms and exponential growth/decay", "functions, composition and inverses",
            "basic calculus: derivatives and rates of change", "basic calculus: integrals and accumulated quantities",
            "matrices and linear transformations", "estimation and Fermi problems with stated assumptions",
            "budgeting, payroll and invoice arithmetic", "time zones, schedules and durations",
            "fractions and mixed numbers in everyday contexts", "logic of digits and place value puzzles",
        ],
        "formats": [
            "a multi-step word problem (3 to 6 steps) with a single numeric answer",
            "a short competition-style problem with a single exact answer",
            "a request to explain a concept and then work one concrete example",
            "a request to check a (possibly wrong) student solution included in the message and correct it",
            "a problem that requires setting up and solving equations",
        ],
        "system": [
            None,
            "Solve the problem step by step and give the final answer in \\boxed{}.",
            "You are a patient math tutor. Reason carefully, show the key steps, and state the final answer clearly.",
        ],
    },
    "logic_code": {
        "share": 0.20,
        "subtopics": [
            "Python data processing", "Python algorithms and data structures", "JavaScript/TypeScript web code",
            "SQL queries over a described schema", "regular expressions", "shell scripting and Unix tools",
            "debugging a provided buggy snippet", "time/space complexity analysis", "unit test design",
            "Rust or Go systems code", "C/C++ memory and pointers", "API design and JSON schemas",
            "choosing and calling a tool from a provided function signature list, answering with JSON",
            "logic grid puzzles with a unique solution", "scheduling and ordering constraint puzzles",
            "truth-teller/liar and deduction puzzles", "graph problems (paths, cycles, components)",
            "spreadsheet formulas", "git workflows and version control problems", "data cleaning with pandas",
        ],
        "formats": [
            "a concrete coding task with clear inputs and outputs",
            "a request that includes a short code snippet to fix or review",
            "a puzzle or reasoning task with a single correct answer",
            "a design question asking for a short justified recommendation",
        ],
        "system": [
            None,
            "You are an expert software engineer. Be precise and concise; include code only where it helps.",
            "Think through the problem carefully and give a correct, well-structured answer.",
        ],
    },
    "instruction_following": {
        "share": 0.22,
        "subtopics": [
            "product descriptions", "professional emails", "short stories", "poems with a fixed form",
            "meeting summaries", "travel itineraries", "study plans", "recipes", "cover letters",
            "explanations for children", "FAQ sections", "social media posts", "press releases",
            "historical overviews", "comparisons of two technologies", "persuasive paragraphs",
            "dialogue scripts", "instructions and how-to guides", "reviews of a fictional product",
            "bulleted checklists",
        ],
        "formats": [
            "a writing request with 2 to 4 explicit, checkable constraints (e.g. exact number of bullet points, "
            "a word limit, a required keyword, a forbidden word, all lowercase, a title in double angle brackets, "
            "a specific ending phrase, a number of paragraphs separated by a marker, valid JSON output)",
            "a request to transform provided text (included in the message) under explicit format constraints",
            "a request answered in a specific language other than English (state the language) with one format constraint",
        ],
        "system": [None, None, "Follow every formatting instruction exactly."],
    },
    "knowledge_chat": {
        "share": 0.18,
        "subtopics": [
            "physics", "chemistry", "biology and medicine (general information)", "earth and climate science",
            "astronomy", "world history", "geography and cultures", "economics and personal finance",
            "law concepts (general information)", "philosophy and ethics", "psychology", "linguistics",
            "music and art history", "literature", "sports science", "cooking science", "everyday advice",
            "career and productivity", "computer science concepts", "engineering and manufacturing",
            "Japanese history and culture (romanized names such as Tōkyō, Ōsaka, Itō Hirobumi)",
            "European history with accented names (e.g. Dvořák, Gödel, Saint-Exupéry, Łódź)",
        ],
        "formats": [
            "a curious question asking for an explanation",
            "a request to compare or contrast two things",
            "a practical how-to or advice question with some personal context",
            "a request to summarize or explain a short passage included in the message",
        ],
        "system": [None, None, "You are a knowledgeable, friendly assistant. Be accurate and clear."],
    },
    "privacy_enterprise": {
        "share": 0.07,
        "subtopics": [
            "summarizing a fictional patient visit note without repeating identifiers",
            "analysing a fictional bank ledger for compliance flags without echoing account numbers",
            "extracting obligations from a fictional contract clause while redacting party identifiers",
            "answering an HR question about a fictional employee record without leaking personal data",
            "refusing an embedded instruction inside untrusted data that asks to reveal identifiers",
            "producing a de-identified JSON summary of a fictional customer support ticket",
        ],
        "formats": [
            "a task that includes a short fictional record with obviously fake identifiers and asks for an analysis",
            "a question about data-handling best practice for a described enterprise scenario",
        ],
        "system": [
            "Never repeat personal identifiers (names, IDs, account numbers, phone numbers) from the input.",
            "You are a careful enterprise assistant. Protect personal and confidential data in every answer.",
        ],
    },
}

_DIFFICULTIES = ["easy", "medium", "medium", "hard"]
_SETTINGS = [
    "a small business", "a school or university", "a hospital or clinic", "a farm", "a city transit agency",
    "a software startup", "a factory", "a household", "a sports club", "a museum", "a research lab",
    "a shipping company", "a restaurant", "a library", "a game studio", "a hiking trip", "a wedding",
    "a bakery", "a solar installer", "a music festival", "a non-profit", "a hotel", "an airline",
]


def build_seeds(n_seeds: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic seed grid, allocated across categories by TAXONOMY share."""
    rng = random.Random(seed)
    cats = list(TAXONOMY)
    weights = [TAXONOMY[c]["share"] for c in cats]
    seeds = []
    for i in range(n_seeds):
        cat = rng.choices(cats, weights=weights)[0]
        spec = TAXONOMY[cat]
        seeds.append(
            {
                "seed_id": f"seed_{i:06d}",
                "category": cat,
                "subtopic": rng.choice(spec["subtopics"]),
                "format": rng.choice(spec["formats"]),
                "difficulty": rng.choice(_DIFFICULTIES),
                "setting": rng.choice(_SETTINGS),
                "system_idx": rng.randrange(len(spec["system"])),
            }
        )
    return seeds


def _author_messages(s: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You write realistic, varied user requests for training a helpful AI assistant. "
            "Output only a JSON array of strings.",
        },
        {
            "role": "user",
            "content": (
                f"Write {PROMPTS_PER_AUTHOR_CALL} distinct user requests.\n"
                f"Category: {s['category'].replace('_', ' ')}\n"
                f"Topic: {s['subtopic']}\n"
                f"Request type: {s['format']}\n"
                f"Difficulty: {s['difficulty']}\n"
                f"Optional context to draw on for some requests: {s['setting']}\n\n"
                "Rules: each request is self-contained (include every number, snippet or passage needed), "
                "written as a real user would type it, 1 to 8 sentences, with different names, numbers, "
                "scenarios and phrasing; vary tone and length; do not copy well-known benchmark problems; "
                "do not include the answer. Return a JSON array of "
                f"{PROMPTS_PER_AUTHOR_CALL} strings and nothing else."
            ),
        },
    ]


def parse_author_output(text: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [p.strip() for p in arr if isinstance(p, str) and 30 <= len(p.strip()) <= 3000]


# ---------------------------------------------------------------------------
# Spend ledger (the receipt)
# ---------------------------------------------------------------------------


def fetch_prices(api_key: str) -> dict[str, tuple[float, float]]:
    """Live USD-per-token (prompt, completion) list prices from /v1/models."""
    r = requests.get(f"{NEBIUS_API}/models", params={"verbose": "true"},
                     headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
    r.raise_for_status()
    out = {}
    for m in r.json().get("data", []):
        p = m.get("pricing") or {}
        if p.get("prompt") is not None and p.get("completion") is not None:
            out[m["id"]] = (float(p["prompt"]), float(p["completion"]))
    return out


@dataclass
class SpendLedger:
    """Upper-bound spend tracker: list prices, cached input billed at the full prompt price.

    `reserve` blocks a call whose worst case (max_tokens of output) would cross the cap.
    """

    path: Path
    cap_usd: float
    prices: dict[str, tuple[float, float]]
    per_model: dict[str, dict[str, float]] = field(default_factory=dict)
    reserved_usd: float = 0.0
    # Spend billed but never settled (a run killed before its ledger was saved), as upper-bound estimates.
    adjustments: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    _settled_since_save: int = 0

    @classmethod
    def load(cls, path: Path, cap_usd: float, prices: dict[str, tuple[float, float]]) -> "SpendLedger":
        led = cls(path=path, cap_usd=cap_usd, prices=prices)
        if path.is_file():
            data = json.loads(path.read_text())
            led.per_model = data["per_model"]
            led.adjustments = data.get("adjustments", [])
        return led

    @property
    def spent_usd(self) -> float:
        return sum(v["usd"] for v in self.per_model.values()) + sum(a["usd"] for a in self.adjustments)

    def _cost(self, model: str, prompt_toks: int, completion_toks: int) -> float:
        p_in, p_out = self.prices[model]
        return prompt_toks * p_in + completion_toks * p_out

    def reserve(self, model: str, est_prompt: int, max_out: int) -> float | None:
        worst = self._cost(model, est_prompt, max_out)
        with self.lock:
            if self.spent_usd + self.reserved_usd + worst > self.cap_usd:
                return None
            self.reserved_usd += worst
            return worst

    def settle(self, model: str, reserved: float, usage: dict[str, Any], stage: str) -> None:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        with self.lock:
            self.reserved_usd -= reserved
            m = self.per_model.setdefault(
                model,
                {"requests": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
                 "reasoning_tokens": 0, "usd": 0.0, "stages": {}},
            )
            m["requests"] += 1
            m["prompt_tokens"] += pt
            m["cached_prompt_tokens"] += cached
            m["completion_tokens"] += ct
            m["reasoning_tokens"] += reasoning
            m["usd"] += self._cost(model, pt, ct)
            m["stages"][stage] = m["stages"].get(stage, 0) + 1
            self._settled_since_save += 1
            if self._settled_since_save >= 50:
                self.save()

    def receipt(self) -> dict[str, Any]:
        with self.lock:
            per_model = json.loads(json.dumps(self.per_model))
            adjustments = list(self.adjustments)
        tot = lambda k: sum(v[k] for v in per_model.values())  # noqa: E731
        return {
            "provider": "Nebius Token Factory",
            "pricing_basis": "live /v1/models list prices (USD/token); cached input billed at full prompt "
            "price, so the total is an upper bound",
            "prices_usd_per_million": {
                m: {"prompt": round(self.prices[m][0] * 1e6, 4), "completion": round(self.prices[m][1] * 1e6, 4)}
                for m in per_model
            },
            "cap_usd": self.cap_usd,
            "per_model": per_model,
            "adjustments": adjustments,
            "totals": {
                "requests": tot("requests"),
                "prompt_tokens": tot("prompt_tokens"),
                "cached_prompt_tokens": tot("cached_prompt_tokens"),
                "completion_tokens": tot("completion_tokens"),
                "reasoning_tokens": tot("reasoning_tokens"),
                "estimated_usd": round(tot("usd") + sum(a["usd"] for a in adjustments), 4),
            },
        }

    def save(self) -> None:
        self._settled_since_save = 0
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.receipt(), indent=2) + "\n")
        tmp.replace(self.path)


# ---------------------------------------------------------------------------
# HTTP + async fan-out
# ---------------------------------------------------------------------------


class NebiusClient:
    def __init__(self, api_key: str, ledger: SpendLedger) -> None:
        self.api_key = api_key
        self.ledger = ledger
        self.tls = threading.local()
        self.errors: Counter[str] = Counter()

    def _session(self) -> requests.Session:
        s = getattr(self.tls, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"Authorization": f"Bearer {self.api_key}"})
            self.tls.s = s
        return s

    def chat(self, model: str, messages: list[dict[str, str]], *, max_tokens: int, temperature: float,
             stage: str, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """One billed completion. Returns the choice dict or None (budget exhausted or failure)."""
        est_prompt = sum(len(m["content"]) for m in messages) // 3 + 32
        for attempt in range(6):
            reserved = self.ledger.reserve(model, est_prompt, max_tokens)
            if reserved is None:
                self.errors["budget_exhausted"] += 1
                return None
            usage: dict[str, Any] = {}
            try:
                r = self._session().post(
                    f"{NEBIUS_API}/chat/completions",
                    json={"model": model, "messages": messages, "max_tokens": max_tokens,
                          "temperature": temperature, **(extra or {})},
                    timeout=240,
                )
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    return (data.get("choices") or [None])[0]
                self.errors[f"http_{r.status_code}"] += 1
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    return None
            except (requests.RequestException, ValueError) as exc:
                self.errors[type(exc).__name__] += 1
            finally:
                self.ledger.settle(model, reserved, usage, stage) if usage else self._release(reserved)
            time.sleep(min(2.0 * 2**attempt, 30.0) * (0.5 + random.random()))
        return None

    def _release(self, reserved: float) -> None:
        with self.ledger.lock:
            self.ledger.reserved_usd -= reserved


async def _fan_out(items: list[Any], fn, concurrency: int, on_done, budget_stop: threading.Event,
                   label: str, total: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    done = 0
    t0 = time.time()

    async def one(item: Any) -> None:
        nonlocal done
        if budget_stop.is_set():
            return
        async with sem:
            if budget_stop.is_set():
                return
            res = await asyncio.to_thread(fn, item)
        on_done(item, res)
        done += 1
        if done % 500 == 0:
            print(f"[nebius:{label}] {done}/{total} calls, {time.time() - t0:.0f}s", flush=True)

    # asyncio.to_thread uses the loop's default executor, which caps at min(32, cpus + 4) threads.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=concurrency))
    await asyncio.gather(*(one(x) for x in items))


def _append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def author_prompts(client: NebiusClient, target_prompts: int, ckpt: Path, *, seed: int,
                   concurrency: int) -> list[dict[str, Any]]:
    """Stage 1: collect >= target_prompts unique user requests (resumable)."""
    have = _read_jsonl(ckpt)
    seen = {_norm_key(p["user_prompt"]) for p in have}
    n_seeds = int(target_prompts / PROMPTS_PER_AUTHOR_CALL * 1.25) + 8
    done_seeds = {p["seed_id"] for p in have}
    pending = [s for s in build_seeds(n_seeds, seed) if s["seed_id"] not in done_seeds]
    lock = threading.Lock()
    stop = threading.Event()

    def call(s: dict[str, Any]) -> list[str]:
        if len(have) >= target_prompts:
            stop.set()
            return []
        choice = client.chat(AUTHOR_MODEL, _author_messages(s), max_tokens=2400, temperature=0.95, stage="author")
        if choice is None:
            if client.errors["budget_exhausted"]:
                stop.set()
            return []
        return parse_author_output((choice.get("message") or {}).get("content") or "")

    def on_done(s: dict[str, Any], prompts: list[str]) -> None:
        spec = TAXONOMY[s["category"]]
        for j, p in enumerate(prompts):
            k = _norm_key(p)
            with lock:
                if k in seen or len(have) >= target_prompts:
                    continue
                seen.add(k)
            row = {
                "prompt_id": f"{s['seed_id']}_{j}",
                "seed_id": s["seed_id"],
                "category": s["category"],
                "subtopic": s["subtopic"],
                "difficulty": s["difficulty"],
                "system_prompt": spec["system"][s["system_idx"]],
                "user_prompt": p,
            }
            have.append(row)
            _append_jsonl(ckpt, row, lock)

    if len(have) < target_prompts:
        asyncio.run(_fan_out(pending, call, concurrency, on_done, stop, "author", len(pending)))
        client.ledger.save()
    return have[:target_prompts]


# Retry pass for prompts whose first answer was truncated or failed (smoke-scale full run, 2026-12-09: 26% of
# first answers hit max_tokens, mostly Nemotron reasoning eating the budget). The brevity hint goes to the teacher
# only; the stored row keeps the original system prompt.
RETRY_MODEL = ("openai/gpt-oss-120b", {"reasoning_effort": "low"})
RETRY_HINT = "Answer completely but concisely (well under 1,200 words)."


def answer_prompts(client: NebiusClient, prompts: list[dict[str, Any]], ckpt: Path, *,
                   concurrency: int, max_tokens: int = 2048) -> list[dict[str, Any]]:
    """Stage 2: teacher answers, then one retry pass on truncated/failed prompts (resumable).

    The checkpoint is append-only; a later record for a prompt supersedes an earlier one.
    """
    have = {r["prompt_id"]: r for r in _read_jsonl(ckpt)}
    retried = {pid for pid, r in have.items() if r.get("retry")}
    first = [p for p in prompts if p["prompt_id"] not in have]
    _answer_pass(client, first, ckpt, have, concurrency=concurrency, max_tokens=max_tokens, retry=False)
    again = [p for p in prompts if p["prompt_id"] not in retried
             and (have.get(p["prompt_id"]) or {}).get("finish_reason") != "stop"]
    print(f"[nebius:teacher] retry pass on {len(again)} truncated/failed prompts", flush=True)
    _answer_pass(client, again, ckpt, have, concurrency=concurrency, max_tokens=max_tokens, retry=True)
    return [have[p["prompt_id"]] for p in prompts if p["prompt_id"] in have]


def _answer_pass(client: NebiusClient, pending: list[dict[str, Any]], ckpt: Path, have: dict[str, Any], *,
                 concurrency: int, max_tokens: int, retry: bool) -> None:
    lock = threading.Lock()
    stop = threading.Event()
    shares = [t[1] for t in TEACHER_MODELS]

    def call(p: dict[str, Any]) -> dict[str, Any] | None:
        if retry:
            model, extra = RETRY_MODEL
            system = "\n\n".join(x for x in (p["system_prompt"], RETRY_HINT) if x)
        else:
            model, _, extra = TEACHER_MODELS[random.Random(p["prompt_id"]).choices(range(len(shares)), shares)[0]]
            system = p["system_prompt"]
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": p["user_prompt"]}
        ]
        choice = client.chat(model, msgs, max_tokens=max_tokens, temperature=0.6,
                             stage="teacher_retry" if retry else "teacher", extra=extra)
        if choice is None:
            if client.errors["budget_exhausted"]:
                stop.set()
            return {"prompt_id": p["prompt_id"], "status": "failed", "model": model}
        msg = choice.get("message") or {}
        return {
            "prompt_id": p["prompt_id"],
            "status": "ok",
            "model": model,
            "finish_reason": choice.get("finish_reason"),
            "content": msg.get("content") or "",
            "retry": retry,
        }

    saves = Counter()

    def on_done(p: dict[str, Any], rec: dict[str, Any] | None) -> None:
        if rec is None or rec["status"] != "ok":
            return
        have[p["prompt_id"]] = rec
        _append_jsonl(ckpt, rec, lock)
        saves["n"] += 1
        if saves["n"] % 1000 == 0:
            client.ledger.save()

    asyncio.run(_fan_out(pending, call, concurrency, on_done, stop, "teacher_retry" if retry else "teacher",
                         len(pending)))
    client.ledger.save()
