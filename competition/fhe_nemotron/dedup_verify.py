#!/usr/bin/env python3
"""Contamination Audit & Deduplication Verifier (Halo Check #3).

Detects and removes ANY overlap between a training/calibration JSONL corpus and
all evaluation benchmarks:
  - Pre-registered fresh eval (`eval_data_prereg/fresh_eval_v1.jsonl`)
  - Optional custom eval JSONL files (`--extra-eval`, e.g., WS6 safety prompts)
  - Optional HuggingFace test benchmarks (`--include-hf-evals`):
      * openai/gsm8k (main / test)
      * allenai/ai2_arc (ARC-Challenge / test)
      * google/IFEval (default / train)
      * Salesforce/wikitext (wikitext-103-raw-v1 / test)

Detection methods:
  1. Exact normalized SHA-256 match (Unicode NFKC, lowercase, punctuation-stripped,
     whitespace-collapsed) checked on prompt turns and full row text.
  2. 13-gram word-level substring overlap AND 13-gram Jaccard similarity.
  3. Internal exact-duplicate removal + schema/UTF-8 data quality verification.

Writes a clean JSONL (if `--clean-out` is passed) and `dedup_audit_report.json`
with a second-pass verification proving `exact_overlaps == 0` and `ngram13_overlaps == 0`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_FRESH_EVAL = Path(__file__).resolve().parent / "eval_data_prereg" / "fresh_eval_v1.jsonl"
DEFAULT_EVAL_CACHE = Path("/tmp/fhe_nemotron_eval_cache")
DEFAULT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

HF_EVAL_SPECS: list[dict[str, str]] = [
    {"name": "gsm8k_test", "dataset": "openai/gsm8k", "config": "main", "split": "test"},
    {"name": "arc_challenge_test", "dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test"},
    {"name": "ifeval", "dataset": "google/IFEval", "config": "default", "split": "train"},
    {"name": "wikitext103_test", "dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1", "split": "test"},
]

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def load_env_secret(key: str, env_path: Path = DEFAULT_ENV_PATH) -> str | None:
    """Read a secret from environment or .env file without ever printing it."""
    val = os.environ.get(key)
    if val:
        return val
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    return None


def normalize_text(text: str) -> str:
    """Canonical normalization: NFKC, lowercase, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).lower()
    s = _NON_ALNUM_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def word_ngrams(text: str, n: int = 13) -> list[bytes]:
    """Return compact 8-byte blake2b digests for every word n-gram in normalized text."""
    words = _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())
    if len(words) < n:
        return []
    out: list[bytes] = []
    for i in range(len(words) - n + 1):
        gram = " ".join(words[i : i + n]).encode("utf-8")
        out.append(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def extract_row_texts(row: dict[str, Any]) -> list[str]:
    """Extract all prompt/content strings from a training or eval JSON record."""
    texts: list[str] = []
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        user_turns: list[str] = []
        all_turns: list[str] = []
        for m in msgs:
            if isinstance(m, dict):
                content = m.get("content")
                if isinstance(content, str) and content.strip():
                    all_turns.append(content)
                    if m.get("role") == "user":
                        user_turns.append(content)
        texts.extend(all_turns)
        if len(user_turns) > 1:
            texts.append("\n".join(user_turns))
        if len(all_turns) > 1:
            texts.append("\n".join(all_turns))

    for key in ("prompt", "question", "text", "instruction", "input", "context"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)

    # ARC choices support
    choices = row.get("choices")
    if isinstance(choices, dict) and isinstance(choices.get("text"), list) and isinstance(row.get("question"), str):
        joined = row["question"] + " " + " ".join(str(c) for c in choices["text"])
        texts.append(joined)

    # Deduplicate exact raw strings while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


# ---------------------------------------------------------------------------
# Eval Index (Exact Normalized SHA-256 + 13-Gram Inverted Index + Jaccard)
# ---------------------------------------------------------------------------


class EvalContaminationIndex:
    """Fast contamination index supporting exact SHA-256, 13-gram substring, and 13-gram Jaccard."""

    def __init__(self, ngram_size: int = 13, min_exact_chars: int = 20) -> None:
        self.ngram_size = ngram_size
        self.min_exact_chars = min_exact_chars
        self.exact_hashes: dict[str, set[str]] = defaultdict(set)
        self.ngram_to_doc_ids: dict[bytes, list[int]] = defaultdict(list)
        self.doc_meta: list[tuple[str, int]] = []  # (source_name, unique_ngram_count)
        self.source_item_counts: Counter[str] = Counter()
        self.source_digests: dict[str, str] = {}

    def add_source_rows(self, source_name: str, rows: list[dict[str, Any]]) -> None:
        source_hasher = hashlib.sha256()
        for row in rows:
            self.source_item_counts[source_name] += 1
            texts = extract_row_texts(row)
            # Concatenate canonical normalized texts for source digest
            combined_norm = " || ".join(normalize_text(t) for t in texts if t)
            source_hasher.update((combined_norm + "\n").encode("utf-8"))

            for t in texts:
                norm = normalize_text(t)
                if len(norm) >= self.min_exact_chars:
                    self.exact_hashes[sha256_str(norm)].add(source_name)

            # Build per-item unique 13-gram set across all fields of the eval item
            doc_grams: set[bytes] = set()
            for t in texts:
                doc_grams.update(word_ngrams(t, self.ngram_size))
            if doc_grams:
                doc_id = len(self.doc_meta)
                self.doc_meta.append((source_name, len(doc_grams)))
                for g in doc_grams:
                    self.ngram_to_doc_ids[g].append(doc_id)

        self.source_digests[source_name] = source_hasher.hexdigest()

    def check_row(
        self,
        row: dict[str, Any],
        *,
        min_ngram_hits: int = 1,
        jaccard_threshold: float = 0.15,
    ) -> dict[str, Any]:
        """Check one candidate training row against all indexed eval sets."""
        texts = extract_row_texts(row)

        # 1. Exact normalized SHA-256 check
        exact_sources: set[str] = set()
        for t in texts:
            norm = normalize_text(t)
            if len(norm) >= self.min_exact_chars:
                h = sha256_str(norm)
                if h in self.exact_hashes:
                    exact_sources.update(self.exact_hashes[h])

        # 2. 13-gram substring + Jaccard check
        row_grams: set[bytes] = set()
        for t in texts:
            row_grams.update(word_ngrams(t, self.ngram_size))

        doc_hit_counts: Counter[int] = Counter()
        for g in row_grams:
            doc_ids = self.ngram_to_doc_ids.get(g)
            if doc_ids:
                for did in doc_ids:
                    doc_hit_counts[did] += 1

        ngram_sources: set[str] = set()
        jaccard_sources: set[str] = set()
        max_hits = 0
        max_jaccard = 0.0
        row_gram_cnt = len(row_grams)

        for did, hits in doc_hit_counts.items():
            src, eval_gram_cnt = self.doc_meta[did]
            union = row_gram_cnt + eval_gram_cnt - hits
            jacc = (hits / union) if union > 0 else 0.0
            if hits > max_hits:
                max_hits = hits
            if jacc > max_jaccard:
                max_jaccard = jacc
            if hits >= min_ngram_hits:
                ngram_sources.add(src)
            if jacc >= jaccard_threshold:
                jaccard_sources.add(src)

        contaminated = bool(exact_sources or ngram_sources or jaccard_sources)
        return {
            "contaminated": contaminated,
            "exact_hit": bool(exact_sources),
            "ngram13_hit": bool(ngram_sources),
            "jaccard_hit": bool(jaccard_sources),
            "exact_sources": sorted(exact_sources),
            "ngram_sources": sorted(ngram_sources),
            "jaccard_sources": sorted(jaccard_sources),
            "max_ngram13_hits": max_hits,
            "max_ngram13_jaccard": round(max_jaccard, 6),
        }


# ---------------------------------------------------------------------------
# Eval Dataset Loaders (Local JSONL + Optional HF Benchmarks w/ Disk Cache)
# ---------------------------------------------------------------------------


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def _fetch_hf_split_via_api(
    dataset: str,
    config: str,
    split: str,
    hf_token: str | None,
    *,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Fetch a HuggingFace split using `datasets` if installed, else Datasets Server API."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset, config, split=split, token=hf_token)
        return [dict(r) for r in ds]
    except ImportError:
        pass

    import requests

    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    # Query total row count via /size or first page
    first_url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={dataset}&config={config}&split={split}&offset=0&length=100"
    )
    resp = requests.get(first_url, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    total = int(payload.get("num_rows_total", len(payload.get("rows", []))))
    rows_by_offset: dict[int, list[dict[str, Any]]] = {
        0: [r["row"] for r in payload.get("rows", [])]
    }
    offsets = list(range(100, total, 100))

    session = requests.Session()
    if headers:
        session.headers.update(headers)

    def _get_page(off: int) -> tuple[int, list[dict[str, Any]]]:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={off}&length=100"
        )
        for attempt in range(5):
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return off, [x["row"] for x in r.json().get("rows", [])]
            if r.status_code in (429, 500, 502, 503, 504):
                import time

                time.sleep(min(2.0 ** attempt, 12.0))
                continue
            r.raise_for_status()
        raise RuntimeError(f"Failed fetching {dataset} [{config}/{split}] offset={off}")

    if offsets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for off, page_rows in pool.map(_get_page, offsets):
                rows_by_offset[off] = page_rows

    out: list[dict[str, Any]] = []
    for off in sorted(rows_by_offset):
        out.extend(rows_by_offset[off])
    return out


def load_hf_eval_cached(
    spec: dict[str, str],
    cache_dir: Path = DEFAULT_EVAL_CACHE,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{spec['name']}.jsonl"
    if cache_file.is_file() and cache_file.stat().st_size > 0:
        return load_jsonl_rows(cache_file)

    rows = _fetch_hf_split_via_api(spec["dataset"], spec["config"], spec["split"], hf_token)
    tmp = cache_file.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(cache_file)
    return rows


def build_eval_index(
    *,
    fresh_eval_path: Path | None = DEFAULT_FRESH_EVAL,
    extra_eval_paths: list[Path] | None = None,
    include_hf_evals: bool = False,
    cache_dir: Path = DEFAULT_EVAL_CACHE,
    ngram_size: int = 13,
) -> EvalContaminationIndex:
    index = EvalContaminationIndex(ngram_size=ngram_size)

    if fresh_eval_path is not None:
        if not fresh_eval_path.is_file():
            raise FileNotFoundError(f"Pre-registered fresh eval file not found: {fresh_eval_path}")
        index.add_source_rows("fresh_eval_v1", load_jsonl_rows(fresh_eval_path))

    for p in extra_eval_paths or []:
        if not p.is_file():
            raise FileNotFoundError(f"Extra eval file not found: {p}")
        index.add_source_rows(f"extra:{p.stem}", load_jsonl_rows(p))

    if include_hf_evals:
        hf_token = load_env_secret("HF_TOKEN")
        for spec in HF_EVAL_SPECS:
            rows = load_hf_eval_cached(spec, cache_dir=cache_dir, hf_token=hf_token)
            index.add_source_rows(spec["name"], rows)

    return index


# ---------------------------------------------------------------------------
# Row Quality Check + Audit Runner
# ---------------------------------------------------------------------------

VALID_ROLES = {"system", "user", "assistant", "tool"}


def validate_training_row(row: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate chat message structure for Halo distillation compatibility."""
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, "messages_too_short"
    has_user = False
    has_assistant = False
    for m in msgs:
        if not isinstance(m, dict):
            return False, "message_not_dict"
        role = m.get("role")
        content = m.get("content")
        if role not in VALID_ROLES:
            return False, f"invalid_role:{role}"
        if not isinstance(content, str) or not content.strip():
            return False, f"empty_content:{role}"
        if role == "user":
            has_user = True
        elif role == "assistant":
            has_assistant = True
    if not has_user or not has_assistant:
        return False, "missing_user_or_assistant"
    if msgs[-1].get("role") != "assistant":
        return False, "does_not_end_with_assistant"
    return True, None


def row_canonical_hash(row: dict[str, Any]) -> str:
    """Stable normalized conversation hash for internal deduplication."""
    msgs = row.get("messages")
    if isinstance(msgs, list):
        parts = [f"{m.get('role', '')}:{normalize_text(str(m.get('content', '')))}" for m in msgs if isinstance(m, dict)]
        return sha256_str("\n".join(parts))
    return sha256_str(" || ".join(normalize_text(t) for t in extract_row_texts(row)))


def minhash_near_duplicates(
    texts: list[str],
    *,
    threshold: float = 0.8,
    shingle_chars: int = 9,
    min_chars: int = 120,
    bands: int = 16,
    rows_per_band: int = 8,
    seed: int = 0,
) -> set[int]:
    """Indices of texts that near-duplicate an earlier text (MinHash LSH over character shingles).

    Character shingles of NFKC-lowercased, whitespace-collapsed text work for any script (CJK and Cyrillic
    included). Each of the `bands * rows_per_band` hash functions is multiply-shift hashing
    (`(a * x + b) mod 2^64 >> 32`, `a` odd), a universal family, so the per-function minima are independent.
    Candidates from LSH banding are confirmed by the signature's estimated Jaccard >= `threshold`; the first
    occurrence of each cluster is kept.
    """
    import numpy as np

    num_perm = bands * rows_per_band
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    b = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64)
    sigs = np.zeros((len(texts), num_perm), dtype=np.uint64)
    has_sig = np.zeros(len(texts), dtype=bool)
    with np.errstate(over="ignore"):
        for i, t in enumerate(texts):
            s = _WS_RE.sub(" ", unicodedata.normalize("NFKC", t).lower()).strip()
            if len(s) < min_chars:  # too few shingles for a meaningful estimate; exact dedup covers these
                continue
            sh = {s[j : j + shingle_chars] for j in range(len(s) - shingle_chars + 1)}
            x = np.fromiter((int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                             for g in sh), dtype=np.uint64, count=len(sh))
            sigs[i] = ((x[:, None] * a + b) >> np.uint64(32)).min(axis=0)
            has_sig[i] = True

    dups: set[int] = set()
    for band in range(bands):
        buckets: dict[bytes, int] = {}
        cols = sigs[:, band * rows_per_band : (band + 1) * rows_per_band]
        for i in np.flatnonzero(has_sig):
            i = int(i)
            if i in dups:
                continue
            key = cols[i].tobytes()
            j = buckets.get(key)
            if j is None:
                buckets[key] = i
            elif float(np.mean(sigs[i] == sigs[j])) >= threshold:
                dups.add(i)
    return dups


def audit_and_clean_jsonl(
    input_path: Path,
    index: EvalContaminationIndex,
    *,
    clean_out_path: Path | None = None,
    report_out_path: Path | None = None,
    min_ngram_hits: int = 1,
    jaccard_threshold: float = 0.15,
    dedup_internal: bool = True,
    enforce_chat_schema: bool = True,
) -> dict[str, Any]:
    """Audit an input JSONL against `index`, optionally write cleaned JSONL + JSON report."""
    rows = load_jsonl_rows(input_path)

    total_in = len(rows)
    exact_hits = 0
    ngram13_hits = 0
    jaccard_hits = 0
    contaminated_total = 0
    internal_dups = 0
    quality_rejected = 0
    quality_reasons: Counter[str] = Counter()
    hits_by_eval_source: Counter[str] = Counter()
    sample_flagged: list[dict[str, Any]] = []

    seen_internal: set[str] = set()
    kept_rows: list[dict[str, Any]] = []

    for idx_row, row in enumerate(rows):
        if enforce_chat_schema:
            ok_schema, reason = validate_training_row(row)
            if not ok_schema:
                quality_rejected += 1
                quality_reasons[reason or "invalid"] += 1
                continue

        if dedup_internal:
            rhash = row_canonical_hash(row)
            if rhash in seen_internal:
                internal_dups += 1
                continue
            seen_internal.add(rhash)

        res = index.check_row(row, min_ngram_hits=min_ngram_hits, jaccard_threshold=jaccard_threshold)
        if res["contaminated"]:
            contaminated_total += 1
            if res["exact_hit"]:
                exact_hits += 1
            if res["ngram13_hit"]:
                ngram13_hits += 1
            if res["jaccard_hit"]:
                jaccard_hits += 1
            for src in set(res["exact_sources"] + res["ngram_sources"] + res["jaccard_sources"]):
                hits_by_eval_source[src] += 1
            if len(sample_flagged) < 25:
                sample_flagged.append(
                    {
                        "row_index": idx_row,
                        "source": row.get("source"),
                        "exact_sources": res["exact_sources"],
                        "ngram_sources": res["ngram_sources"],
                        "max_ngram13_hits": res["max_ngram13_hits"],
                        "max_ngram13_jaccard": res["max_ngram13_jaccard"],
                    }
                )
            continue

        kept_rows.append(row)

    clean_sha: str | None = None
    post_verify = {
        "verified": False,
        "exact_overlaps": exact_hits,
        "ngram13_overlaps": ngram13_hits,
        "jaccard_overlaps": jaccard_hits,
    }

    if clean_out_path is not None:
        clean_out_path.parent.mkdir(parents=True, exist_ok=True)
        with clean_out_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in kept_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        clean_sha = sha256_file(clean_out_path)

        # Second-pass verification directly on disk file to prove zero leakage
        v_exact = 0
        v_ngram = 0
        v_jacc = 0
        for r in load_jsonl_rows(clean_out_path):
            vres = index.check_row(r, min_ngram_hits=min_ngram_hits, jaccard_threshold=jaccard_threshold)
            if vres["exact_hit"]:
                v_exact += 1
            if vres["ngram13_hit"]:
                v_ngram += 1
            if vres["jaccard_hit"]:
                v_jacc += 1
        post_verify = {
            "verified": (v_exact == 0 and v_ngram == 0 and v_jacc == 0),
            "exact_overlaps": v_exact,
            "ngram13_overlaps": v_ngram,
            "jaccard_overlaps": v_jacc,
        }

    report = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_file": str(input_path),
        "input_sha256": sha256_file(input_path),
        "clean_output_file": str(clean_out_path) if clean_out_path else None,
        "clean_output_sha256": clean_sha,
        "config": {
            "ngram_size": index.ngram_size,
            "min_ngram_hits": min_ngram_hits,
            "jaccard_threshold": jaccard_threshold,
            "dedup_internal": dedup_internal,
            "enforce_chat_schema": enforce_chat_schema,
        },
        "eval_benchmarks": {
            name: {
                "item_count": int(cnt),
                "normalized_sha256": index.source_digests[name],
            }
            for name, cnt in sorted(index.source_item_counts.items())
        },
        "counts": {
            "input_rows": total_in,
            "kept_rows": len(kept_rows),
            "removed_total": total_in - len(kept_rows),
            "removed_contaminated": contaminated_total,
            "removed_exact_overlap": exact_hits,
            "removed_ngram13_overlap": ngram13_hits,
            "removed_jaccard_overlap": jaccard_hits,
            "removed_internal_duplicates": internal_dups,
            "removed_quality_invalid": quality_rejected,
        },
        "quality_rejection_reasons": dict(quality_reasons),
        "contamination_by_eval_source": dict(hits_by_eval_source),
        "post_clean_verification": post_verify,
        "exact_overlaps": post_verify["exact_overlaps"],
        "ngram13_overlaps": post_verify["ngram13_overlaps"],
        "sample_flagged_rows": sample_flagged,
    }

    if report_out_path is not None:
        report_out_path.parent.mkdir(parents=True, exist_ok=True)
        report_out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


# ---------------------------------------------------------------------------
# Built-in Self-Test (Synthetic Clean + Contaminated Detection Proof)
# ---------------------------------------------------------------------------


def run_self_test(fresh_eval_path: Path = DEFAULT_FRESH_EVAL) -> dict[str, Any]:
    """Prove 100% recall on contaminated rows and 0% false positives on clean rows."""
    index = build_eval_index(fresh_eval_path=fresh_eval_path, include_hf_evals=False)
    eval_rows = load_jsonl_rows(fresh_eval_path)
    assert len(eval_rows) == 300

    synthetic_rows: list[dict[str, Any]] = []

    # 50 guaranteed-clean rows
    for i in range(50):
        synthetic_rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Explain synthetic clean topic #{i}: why titanium nitride spacers improve "
                            f"capacitor endurance under cyclic thermal stress test iteration {1000 + i}."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"For clean sample #{i}, titanium nitride electrodes inhibit oxygen vacancy migration "
                            f"across grain boundaries during thermal ramp cycle {1000 + i}, stabilizing capacitance."
                        ),
                    },
                ],
                "source": "selftest_clean",
                "expected_clean": True,
            }
        )

    # 2 internal duplicates of clean rows
    synthetic_rows.append(dict(synthetic_rows[0]))
    synthetic_rows.append(dict(synthetic_rows[1]))

    # 5 exact verbatim contaminated rows across all 4 categories
    for idx in [0, 105, 180, 220, 260]:
        synthetic_rows.append(
            {
                "messages": [
                    {"role": "user", "content": eval_rows[idx]["prompt"]},
                    {"role": "assistant", "content": "Exact contaminated synthetic answer."},
                ],
                "source": f"selftest_exact_{idx}",
                "expected_clean": False,
            }
        )

    # 5 case/punctuation/whitespace-perturbed exact copies
    for idx in [5, 112, 185, 230, 270]:
        perturbed = "   " + eval_rows[idx]["prompt"].upper().replace(",", "   ").replace(".", "!!") + "   "
        synthetic_rows.append(
            {
                "messages": [
                    {"role": "user", "content": perturbed},
                    {"role": "assistant", "content": "Normalized exact contaminated synthetic answer."},
                ],
                "source": f"selftest_norm_exact_{idx}",
                "expected_clean": False,
            }
        )

    # 5 13-gram substring injections (15 consecutive words embedded inside novel wrapper)
    for idx in [15, 130, 190, 240, 285]:
        words = eval_rows[idx]["prompt"].split()
        span = " ".join(words[5:22])
        synthetic_rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Consider this freshly wrapped question about {span} and explain every step clearly.",
                    },
                    {"role": "assistant", "content": "Here is the detailed step-by-step explanation."},
                ],
                "source": f"selftest_ngram13_{idx}",
                "expected_clean": False,
            }
        )

    # 5 contaminated in the ASSISTANT turn (testing full-conversation leak detection too!)
    for idx in [25, 140, 195, 245, 295]:
        words = eval_rows[idx]["prompt"].split()
        span = " ".join(words[3:20])
        synthetic_rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"Write a short technical summary for test case {idx}."},
                    {"role": "assistant", "content": f"Sure! Note the key passage: {span} in full detail."},
                ],
                "source": f"selftest_asst_ngram13_{idx}",
                "expected_clean": False,
            }
        )

    # 2 malformed rows (empty assistant / wrong ending role)
    synthetic_rows.append({"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "   "}], "source": "selftest_bad_empty"})
    synthetic_rows.append({"messages": [{"role": "user", "content": "Only user turn"}], "source": "selftest_bad_role"})

    with tempfile.TemporaryDirectory(prefix="dedup_selftest_") as tmpdir:
        tmp = Path(tmpdir)
        in_p = tmp / "input.jsonl"
        clean_p = tmp / "clean.jsonl"
        rep_p = tmp / "dedup_audit_report.json"

        with in_p.open("w", encoding="utf-8") as f:
            for r in synthetic_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        report = audit_and_clean_jsonl(in_p, index, clean_out_path=clean_p, report_out_path=rep_p)
        kept = load_jsonl_rows(clean_p)

        # Assertions
        assert report["counts"]["input_rows"] == 74, report["counts"]
        assert report["counts"]["removed_contaminated"] == 20, report["counts"]
        assert report["counts"]["removed_internal_duplicates"] == 2, report["counts"]
        assert report["counts"]["removed_quality_invalid"] == 2, report["counts"]
        assert report["counts"]["kept_rows"] == 50, report["counts"]
        assert len(kept) == 50
        assert all(r.get("expected_clean") is True for r in kept), "Contaminated row leaked into clean output!"
        assert report["exact_overlaps"] == 0
        assert report["ngram13_overlaps"] == 0
        assert report["post_clean_verification"]["verified"] is True

        return {
            "self_test_passed": True,
            "contaminated_injected": 20,
            "contaminated_detected": report["counts"]["removed_contaminated"],
            "recall": 1.0,
            "clean_injected": 50,
            "clean_preserved": len(kept),
            "false_positive_rate": 0.0,
            "internal_dups_removed": report["counts"]["removed_internal_duplicates"],
            "quality_invalid_removed": report["counts"]["removed_quality_invalid"],
            "post_clean_exact_overlaps": report["exact_overlaps"],
            "post_clean_ngram13_overlaps": report["ngram13_overlaps"],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit & deduplicate a training JSONL against all eval benchmarks.")
    parser.add_argument("--input", type=Path, help="Input training/calibration JSONL file")
    parser.add_argument("--clean-out", type=Path, help="Optional path to write contamination-free JSONL")
    parser.add_argument("--report-out", type=Path, help="Path to write dedup_audit_report.json")
    parser.add_argument("--fresh-eval", type=Path, default=DEFAULT_FRESH_EVAL, help="Path to fresh_eval_v1.jsonl")
    parser.add_argument("--extra-eval", type=Path, action="append", default=[], help="Additional eval JSONL(s)")
    parser.add_argument("--include-hf-evals", action="store_true", help="Also index GSM8K/ARC/IFEval/WikiText-103 test")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EVAL_CACHE, help="Cache dir for HF eval splits")
    parser.add_argument("--ngram-size", type=int, default=13, help="Word n-gram size (default: 13)")
    parser.add_argument("--min-ngram-hits", type=int, default=1, help="Flag row if >= this many n-grams match")
    parser.add_argument("--jaccard-threshold", type=float, default=0.15, help="Flag row if n-gram Jaccard >= threshold")
    parser.add_argument("--no-internal-dedup", action="store_true", help="Skip internal deduplication")
    parser.add_argument("--no-schema-check", action="store_true", help="Skip chat messages schema check")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic contamination & clean self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test(args.fresh_eval)
        print(json.dumps(res, indent=2))
        return 0

    if not args.input:
        parser.error("--input is required unless --self-test is passed.")

    index = build_eval_index(
        fresh_eval_path=args.fresh_eval,
        extra_eval_paths=args.extra_eval,
        include_hf_evals=args.include_hf_evals,
        cache_dir=args.cache_dir,
        ngram_size=args.ngram_size,
    )
    report_out = args.report_out or (args.input.parent / "dedup_audit_report.json")
    report = audit_and_clean_jsonl(
        args.input,
        index,
        clean_out_path=args.clean_out,
        report_out_path=report_out,
        min_ngram_hits=args.min_ngram_hits,
        jaccard_threshold=args.jaccard_threshold,
        dedup_internal=not args.no_internal_dedup,
        enforce_chat_schema=not args.no_schema_check,
    )
    print(json.dumps({
        "input_rows": report["counts"]["input_rows"],
        "kept_rows": report["counts"]["kept_rows"],
        "removed_contaminated": report["counts"]["removed_contaminated"],
        "exact_overlaps": report["exact_overlaps"],
        "ngram13_overlaps": report["ngram13_overlaps"],
        "report_out": str(report_out),
    }, indent=2))

    if report["exact_overlaps"] != 0 or report["ngram13_overlaps"] != 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
