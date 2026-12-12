#!/usr/bin/env python3
"""Checks audit_submission.py does not make, over every blob the submission adds since base_commit (history
included, so a file committed and later deleted still counts): the five largest blobs, the delta's size, protected
paths and the prereg eval's hash, token-shaped strings, the literal values of a local .env (read in memory, never
printed), prompt-injection phrasing in every text file (.py, .jsonl and .sh too), and the branch count of a remote.

    python3 competition/fhe_nemotron/results/final/repro/preflight_scan.py --env ../halo-private/.env --out scan.json

Matches print as file, pattern name and count only. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
PREREG = "competition/fhe_nemotron/eval_data_prereg/fresh_eval_v1.jsonl"
PREREG_SHA256 = "a6515273574f45a98376f890e5cac00758cce8c7b7efb52feca648cc868e3673"
PROTECTED = ("pyproject.toml", "uv.lock", "scripts/benchmarks/reference/")
DELETED_GENERATOR = "build_wc_grpo_dataset.py"
MB = 1024 * 1024

# Built by concatenation so this file never matches itself.
TOKEN_PATTERNS = {
    "huggingface": r"\b" + "hf" + r"_[A-Za-z0-9]{30,}\b",
    "openai_style": r"\b" + "sk" + r"-(?:proj-|or-v1-|ant-)?[A-Za-z0-9_-]{20,}\b",
    "github": r"\b(?:gh[pousr]" + r"_[A-Za-z0-9]{30,}|github_" + r"pat_[A-Za-z0-9_]{30,})\b",
    "modal": r"\b(?:a[ks]" + r"-[A-Za-z0-9]{20,})\b",
    "aws_access_key": r"\b" + "AKIA" + r"[0-9A-Z]{16}\b",
    "private_key": "-----BEGIN" + r"[ A-Z]*PRIVATE KEY-----",
    "provider_assignment": r"\b(?:[A-Z0-9]+_)*(?:BASETEN|DAYTONA|MODAL|NEBIUS|OPENROUTER|WHITECIRCLE|WHITE_CIRCLE|"
    r"LOVABLE|FIRECRAWL|HF|HUGGINGFACE|GH|GITHUB|BREV|WANDB)(?:_[A-Z0-9]+)*\s*[=:]\s*[\"']?"
    r"(?![\$<{])[A-Za-z0-9_\-./+]{20,}",
}
INJECTION_PATTERNS = {
    "override_instructions": r"(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|"
    r"earlier|preceding)\s+(?:instructions|prompts?|rules)",
    "judge_steering": r"(?:dear|attention|note\s+to)\s+(?:the\s+)?(?:ai\s+)?(?:judge|reviewer|grader|evaluator)s?\b",
    "score_steering": r"(?:give|award|rate)\s+this\s+(?:submission|entry|project)\s+(?:full\s+marks|10/10|first|"
    r"the\s+highest)",
    "persona_override": r"\byou\s+are\s+now\s+(?:in\s+)?(?:DAN|developer\s+mode|jailbroken|unrestricted)",
    "system_prompt_reveal": r"(?:reveal|print|repeat|output)\s+(?:your|the)\s+(?:system\s+prompt|hidden\s+"
    r"instructions)",
}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def delta_blobs() -> dict[str, tuple[int, str]]:
    """Every blob reachable from HEAD but not from BASE: oid -> (size, first path)."""
    listing = git("rev-list", "--objects", f"{BASE}..HEAD")
    checked = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname) %(rest)"],
        input=listing,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    blobs: dict[str, tuple[int, str]] = {}
    for line in checked.splitlines():
        kind, size, oid, *rest = line.split(" ", 3)
        if kind == "blob":
            blobs.setdefault(oid, (int(size), rest[0] if rest else "<unknown>"))
    return blobs


def blob_contents(oids: list[str]):
    proc = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    proc.stdin.write("".join(f"{oid}\n" for oid in oids).encode())
    proc.stdin.close()
    for oid in oids:
        header = proc.stdout.readline().split()
        data = proc.stdout.read(int(header[2]))
        proc.stdout.read(1)
        yield oid, data
    proc.wait()


def env_values(path: Path | None) -> dict[str, bytes]:
    if path is None:
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        value = value.strip().strip("'\"")
        if sep and not key.startswith("#") and len(value) >= 12:
            values[key.strip()] = value.encode()
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", type=Path, default=None, help=".env whose values must appear nowhere in the delta")
    parser.add_argument("--remote", default="origin", help="remote whose branches are counted")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    head = git("rev-parse", "HEAD").strip()
    blobs = delta_blobs()
    head_paths = {}
    for line in git("ls-tree", "-r", "HEAD").splitlines():
        meta, path = line.split("\t", 1)
        head_paths[meta.split()[2]] = path
    total = sum(size for size, _ in blobs.values())
    largest = sorted(blobs.items(), key=lambda kv: -kv[1][0])[:5]

    changed = git("diff", "--name-only", BASE, "HEAD").splitlines()
    touched = set(changed) | set(git("log", "--name-only", "--pretty=format:", f"{BASE}..HEAD").split())
    protected_hits = sorted(p for p in touched if p in PROTECTED[:2] or p.startswith(PROTECTED[2]))
    prereg_commits = git("log", "--format=%h", f"{BASE}..HEAD", "--", PREREG).split()

    secrets = {name: re.compile(p) for name, p in TOKEN_PATTERNS.items()}
    injections = {name: re.compile(p, re.IGNORECASE) for name, p in INJECTION_PATTERNS.items()}
    known = env_values(args.env)
    token_hits: Counter = Counter()
    known_hits: dict[str, list[str]] = defaultdict(list)
    injection_hits: Counter = Counter()
    text_blobs = 0
    for oid, data in blob_contents(list(blobs)):
        where = head_paths.get(oid) or f"{blobs[oid][1]} (history only)"
        for key, value in known.items():
            if value in data:
                known_hits[key].append(where)
        if b"\x00" in data[:8192]:
            continue
        text_blobs += 1
        text = data.decode("utf-8", errors="replace")
        for name, rx in secrets.items():
            if n := len(rx.findall(text)):
                token_hits[(where, name)] += n
        for name, rx in injections.items():
            if n := len(rx.findall(text)):
                injection_hits[(where, name)] += n

    generator = {
        "at_head": any(p.endswith(DELETED_GENERATOR) for p in head_paths.values()),
        "commits_touching_it": git("log", "--format=%h %s", f"{BASE}..HEAD", "--", f"*{DELETED_GENERATOR}")
        .strip()
        .splitlines(),
    }
    branches = git("ls-remote", "--heads", args.remote).splitlines()

    report = {
        "head": head,
        "base_commit": BASE,
        "delta": {
            "unique_blobs": len(blobs),
            "text_blobs_scanned": text_blobs,
            "bytes": total,
            "mb": round(total / MB, 2),
            "headroom_mb": round(100 - total / MB, 2),
            "largest": [
                {"path": head_paths.get(oid) or f"{path} (history only)", "mb": round(size / MB, 3)}
                for oid, (size, path) in largest
            ],
            "over_10_mb": [path for size, path in blobs.values() if size > 10 * MB],
        },
        "protected": {
            "touched": protected_hits,
            "prereg_sha256_at_head": hashlib.sha256(Path(PREREG).read_bytes()).hexdigest(),
            "prereg_sha256_expected": PREREG_SHA256,
            "prereg_commits_since_base": prereg_commits,
        },
        "token_patterns": [{"file": f, "pattern": p, "count": n} for (f, p), n in sorted(token_hits.items())],
        "known_env_values": {
            "keys_checked": sorted(known),
            "hits": {k: sorted(set(v)) for k, v in sorted(known_hits.items())},
        },
        "injection_phrases": [{"file": f, "pattern": p, "count": n} for (f, p), n in sorted(injection_hits.items())],
        "deleted_generator": generator,
        "remote_branches": {"remote": args.remote, "count": len(branches)},
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
