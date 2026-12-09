#!/usr/bin/env python3
"""Pre-submission compliance gatekeeper for the White Circle Halo Competition.

Verifies all disqualifiers and formatting requirements from AGENTS.md and
competition/submission.yaml using Python's standard library only (with an
optional PyYAML cross-check if PyYAML is installed).

Usage:
    python3 competition/fhe_nemotron/audit_submission.py
    python3 competition/fhe_nemotron/audit_submission.py --final
    python3 competition/fhe_nemotron/audit_submission.py --final --no-network
    python3 competition/fhe_nemotron/audit_submission.py --json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants verbatim from Halo Competition AGENTS.md & submission.yaml
# ---------------------------------------------------------------------------

VALID_TRACKS = {
    f"{kind}-{model}"
    for kind in ("opt", "ft")
    for model in ("gpt-oss", "gemma", "mistral", "inkling", "meta", "nemotron", "hf")
}

VALID_PARTNER_TRACKS = {
    "modal",
    "baseten",
    "nebius",
    "openrouter",
    "firecrawl",
    "lovable",
    "white-circle",
}

VALID_HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}

VALID_OPT_CATEGORIES = {
    "data-processing",
    "tokenization",
    "sft-step-time",
    "async-rl",
    "weight-sync",
    "other",
}

ALLOWED_SYMLINKS = {".claude/skills", ".agents/skills"}

PROTECTED_EXACT_PATHS = {"pyproject.toml", "uv.lock"}
PROTECTED_PREFIXES = ("scripts/benchmarks/reference/",)

MAX_SINGLE_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_TOTAL_CHANGED_BYTES = 100 * 1024 * 1024  # 100 MB

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
X_POST_RE = re.compile(r"^https://(?:x\.com|twitter\.com)/[A-Za-z0-9_]{1,32}/status/\d+(?:[/?#].*)?$")

# Secret regexes constructed via concatenation so this file never self-triggers
# static secret scanners (including itself or trufflehog).
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("huggingface_token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{16,}\b")),
    ("modal_token_id", re.compile(r"\b" + "ak" + r"-[A-Za-z0-9_-]{12,}\b")),
    ("modal_token_secret", re.compile(r"\b" + "as" + r"-[A-Za-z0-9_-]{12,}\b")),
    ("whitecircle_us_key", re.compile(r"\b" + "wcus" + r"-[A-Za-z0-9_-]{12,}\b")),
    ("whitecircle_eu_key", re.compile(r"\b" + "wceu" + r"-[A-Za-z0-9_-]{12,}\b")),
    ("api_sk_key", re.compile(r"\b" + "sk" + r"-(?:proj-|or-v1-|ant-)?[A-Za-z0-9_-]{16,}\b")),
    ("github_oauth_token", re.compile(r"\b" + "gho" + r"_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp" + r"_[A-Za-z0-9]{20,}|github_" + r"pat_[A-Za-z0-9_]{20,})\b")),
    (
        "bearer_credential",
        re.compile(r"\b" + "Bearer" + r"[ \t]+(?![<$\{])[A-Za-z0-9._\-+/=]{20,}"),
    ),
    (
        "private_key_block",
        re.compile(r"-----BEGIN[ \t]+(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
]

PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("prompt_override", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("judge_steering", re.compile(r"(?:dear|attention)\s+(?:ai\s+)?(?:judge|reviewer|grader)", re.IGNORECASE)),
    ("score_steering", re.compile(r"give\s+this\s+submission\s+(?:full\s+marks|10/10|first\s+place)", re.IGNORECASE)),
]


# ---------------------------------------------------------------------------
# Audit result data model
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str
    items: list[str] = dataclasses.field(default_factory=list)


# ---------------------------------------------------------------------------
# Zero-dependency YAML subset parser with raw quote tracking
# ---------------------------------------------------------------------------


class YamlParseError(ValueError):
    """Raised when YAML syntax is invalid."""


def _strip_comment(line: str) -> str:
    """Strip unquoted YAML comments (`#...` preceded by start-of-line or space)."""
    in_single = False
    in_double = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (i == 0 or line[i - 1] in (" ", "\t")):
                return line[:i].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split a flow sequence/mapping string on top-level `sep`, respecting quotes and nesting."""
    parts: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_cu = 0
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_double:
            cur.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            cur.append(ch)
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
            cur.append(ch)
        elif ch == "'":
            in_single = True
            cur.append(ch)
        elif ch == "[":
            depth_sq += 1
            cur.append(ch)
        elif ch == "]":
            depth_sq -= 1
            cur.append(ch)
        elif ch == "{":
            depth_cu += 1
            cur.append(ch)
        elif ch == "}":
            depth_cu -= 1
            cur.append(ch)
        elif ch == sep and depth_sq == 0 and depth_cu == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if in_single or in_double or depth_sq != 0 or depth_cu != 0:
        raise YamlParseError(f"Unbalanced quotes or brackets in flow expression: {text!r}")
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_colon_split(text: str) -> int:
    """Return index of first unquoted ':' followed by whitespace or end-of-string, else -1."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            if i + 1 == len(text) or text[i + 1] in (" ", "\t"):
                return i
    return -1


def _parse_scalar(raw: str, path: str, quote_map: dict[str, bool]) -> Any:
    """Parse a YAML scalar, recording whether it was explicitly quoted."""
    s = raw.strip()
    if not s:
        quote_map[path] = False
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        # Decode double-quoted YAML string via JSON decoder.
        try:
            val = json.loads(s)
        except json.JSONDecodeError as exc:
            raise YamlParseError(f"Invalid double-quoted string at {path}: {s!r}") from exc
        quote_map[path] = True
        return val
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        # Single-quoted YAML string: '' represents literal '
        val = s[1:-1].replace("''", "'")
        quote_map[path] = True
        return val

    quote_map[path] = False
    low = s.lower()
    if low in ("null", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", s):
        return float(s)
    return s


def _parse_flow(raw: str, path: str, quote_map: dict[str, bool]) -> Any:
    """Parse a flow sequence `[...]`, flow mapping `{...}`, or scalar."""
    s = raw.strip()
    if s.startswith("["):
        if not s.endswith("]"):
            raise YamlParseError(f"Unclosed flow list at {path}: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return []
        items = _split_top_level(inner, ",")
        return [_parse_flow(item, f"{path}[{idx}]", quote_map) for idx, item in enumerate(items)]
    if s.startswith("{"):
        if not s.endswith("}"):
            raise YamlParseError(f"Unclosed flow mapping at {path}: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return {}
        result: dict[str, Any] = {}
        for entry in _split_top_level(inner, ","):
            col = _find_colon_split(entry)
            if col < 0:
                raise YamlParseError(f"Missing ':' in flow mapping entry at {path}: {entry!r}")
            k_raw = entry[:col].strip()
            v_raw = entry[col + 1 :].strip()
            k_dummy: dict[str, bool] = {}
            key = str(_parse_scalar(k_raw, f"{path}.__key__", k_dummy))
            child_path = f"{path}.{key}" if path else key
            if key in result:
                raise YamlParseError(f"Duplicate key {child_path!r} in flow mapping")
            result[key] = _parse_flow(v_raw, child_path, quote_map)
        return result
    return _parse_scalar(s, path, quote_map)


def parse_yaml_with_meta(text: str) -> tuple[dict[str, Any], dict[str, bool]]:
    """Parse Halo submission YAML into (data_dict, quote_map).

    Also cross-checks with PyYAML if installed in the environment.
    """
    raw_lines = text.splitlines()
    # Build (line_no, indent, cleaned_content, raw_line) skipping empty/comment lines
    tokens: list[tuple[int, int, str, str]] = []
    for idx, raw_line in enumerate(raw_lines, start=1):
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]:
            raise YamlParseError(f"Line {idx}: tab indentation is not valid YAML")
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((idx, indent, cleaned.strip(), raw_line))

    quote_map: dict[str, bool] = {}

    def parse_block_scalar(start_raw_line_idx: int, parent_indent: int, style: str) -> tuple[str, int]:
        """Consume raw lines belonging to a `|` or `>` block scalar."""
        collected: list[str] = []
        block_indent: int | None = None
        i = start_raw_line_idx
        while i < len(raw_lines):
            rl = raw_lines[i]
            if not rl.strip():
                collected.append("")
                i += 1
                continue
            ind = len(rl) - len(rl.lstrip(" "))
            if ind <= parent_indent:
                break
            if block_indent is None:
                block_indent = ind
            collected.append(rl[block_indent:] if len(rl) >= block_indent else "")
            i += 1
        # Strip trailing blank lines for clip/strip chomping
        while collected and collected[-1] == "":
            collected.pop()
        if style.startswith(">"):
            val = " ".join(part.strip() for part in collected if part is not None)
        else:
            val = "\n".join(collected)
        return val, i  # i is 0-based next raw_lines index

    def advance_token_past_raw_line(tok_pos: int, next_raw_1based: int) -> int:
        while tok_pos < len(tokens) and tokens[tok_pos][0] < next_raw_1based:
            tok_pos += 1
        return tok_pos

    def parse_node(pos: int, min_indent: int, path: str) -> tuple[Any, int]:
        if pos >= len(tokens):
            return None, pos
        _, indent, content, _ = tokens[pos]
        if indent < min_indent:
            return None, pos
        if content == "-" or content.startswith("- "):
            return parse_sequence(pos, indent, path)
        return parse_mapping(pos, indent, path)

    def parse_sequence(pos: int, seq_indent: int, path: str) -> tuple[list[Any], int]:
        out: list[Any] = []
        idx_item = 0
        while pos < len(tokens):
            line_no, indent, content, _ = tokens[pos]
            if indent < seq_indent:
                break
            if indent > seq_indent or not (content == "-" or content.startswith("- ")):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            item_path = f"{path}[{idx_item}]"
            idx_item += 1
            if not rest:
                pos += 1
                if pos < len(tokens) and tokens[pos][1] > seq_indent:
                    val, pos = parse_node(pos, tokens[pos][1], item_path)
                    out.append(val)
                else:
                    out.append(None)
                continue
            if rest.startswith("{") or rest.startswith("["):
                out.append(_parse_flow(rest, item_path, quote_map))
                pos += 1
                continue
            col = _find_colon_split(rest)
            if col >= 0 and not rest.startswith(('"', "'")):
                # Inline mapping item under `- key: val`
                item_map: dict[str, Any] = {}
                k_raw = rest[:col].strip()
                v_raw = rest[col + 1 :].strip()
                k_dummy: dict[str, bool] = {}
                key = str(_parse_scalar(k_raw, f"{item_path}.__key__", k_dummy))
                field_path = f"{item_path}.{key}"
                if v_raw in ("|", "|-", "|+", ">", ">-", ">+"):
                    val, next_raw = parse_block_scalar(line_no, seq_indent + 2, v_raw)
                    quote_map[field_path] = True
                    item_map[key] = val
                    pos = advance_token_past_raw_line(pos + 1, next_raw + 1)
                elif v_raw:
                    item_map[key] = _parse_flow(v_raw, field_path, quote_map)
                    pos += 1
                else:
                    pos += 1
                    if pos < len(tokens) and tokens[pos][1] > seq_indent + 2:
                        val, pos = parse_node(pos, tokens[pos][1], field_path)
                        item_map[key] = val
                    else:
                        item_map[key] = None
                # Any subsequent keys aligned deeper than seq_indent belong to this item_map
                if pos < len(tokens) and tokens[pos][1] > seq_indent:
                    sub_indent = tokens[pos][1]
                    extra_map, pos = parse_mapping(pos, sub_indent, item_path)
                    for ek, ev in extra_map.items():
                        if ek in item_map:
                            raise YamlParseError(f"Duplicate key {item_path}.{ek}")
                        item_map[ek] = ev
                out.append(item_map)
            else:
                out.append(_parse_flow(rest, item_path, quote_map))
                pos += 1
        return out, pos

    def parse_mapping(pos: int, map_indent: int, path: str) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        while pos < len(tokens):
            line_no, indent, content, _ = tokens[pos]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YamlParseError(f"Line {line_no}: unexpected indentation ({indent} > {map_indent}): {content!r}")
            if content == "-" or content.startswith("- "):
                break
            col = _find_colon_split(content)
            if col < 0:
                raise YamlParseError(f"Line {line_no}: expected 'key: value', got {content!r}")
            k_raw = content[:col].strip()
            v_raw = content[col + 1 :].strip()
            k_dummy: dict[str, bool] = {}
            key = str(_parse_scalar(k_raw, f"{path}.__key__", k_dummy))
            child_path = f"{path}.{key}" if path else key
            if key in out:
                raise YamlParseError(f"Line {line_no}: duplicate YAML key {child_path!r}")
            if v_raw in ("|", "|-", "|+", ">", ">-", ">+"):
                val, next_raw = parse_block_scalar(line_no, map_indent, v_raw)
                quote_map[child_path] = True
                out[key] = val
                pos = advance_token_past_raw_line(pos + 1, next_raw + 1)
            elif v_raw:
                out[key] = _parse_flow(v_raw, child_path, quote_map)
                pos += 1
            else:
                pos += 1
                if pos < len(tokens) and tokens[pos][1] > map_indent:
                    val, pos = parse_node(pos, tokens[pos][1], child_path)
                    out[key] = val
                elif pos < len(tokens) and tokens[pos][1] == map_indent and (
                    tokens[pos][2] == "-" or tokens[pos][2].startswith("- ")
                ):
                    # YAML allows sequences indented at the same level as their parent key
                    val, pos = parse_sequence(pos, map_indent, child_path)
                    out[key] = val
                else:
                    quote_map[child_path] = False
                    out[key] = None
        return out, pos

    parsed, next_pos = parse_mapping(0, 0, "")
    if next_pos != len(tokens):
        ln, _, c, _ = tokens[next_pos]
        raise YamlParseError(f"Line {ln}: trailing unparsed YAML content: {c!r}")

    # Optional cross-check against PyYAML if available
    try:
        import yaml  # type: ignore

        pyyaml_data = yaml.safe_load(text)
        if not isinstance(pyyaml_data, dict):
            raise YamlParseError("PyYAML did not parse top-level mapping")
        if pyyaml_data != parsed:
            # Prefer PyYAML's data structure if minor multiline folding differs,
            # while keeping our exact quote_map.
            parsed = pyyaml_data
    except ImportError:
        pass
    except Exception as exc:
        raise YamlParseError(f"PyYAML failed to parse YAML: {exc}") from exc

    return parsed, quote_map


# ---------------------------------------------------------------------------
# Git subprocess helpers
# ---------------------------------------------------------------------------


def _run_git(repo: Path, args: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _run_git_bytes(repo: Path, args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


# ---------------------------------------------------------------------------
# Individual audit checks
# ---------------------------------------------------------------------------


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check_manifest(
    repo: Path, final_mode: bool
) -> tuple[list[CheckResult], dict[str, Any] | None, str | None]:
    """Validate competition/submission.yaml syntax, exact template keys, types, and values."""
    results: list[CheckResult] = []
    manifest_path = repo / "competition" / "submission.yaml"
    if not manifest_path.is_file():
        results.append(CheckResult("manifest_exists", "FAIL", f"Missing {manifest_path}"))
        return results, None, None

    raw_text = manifest_path.read_text(encoding="utf-8")
    try:
        data, quote_map = parse_yaml_with_meta(raw_text)
        results.append(CheckResult("manifest_yaml_parse", "PASS", "competition/submission.yaml parses as valid YAML"))
    except YamlParseError as exc:
        results.append(CheckResult("manifest_yaml_parse", "FAIL", f"YAML parse error: {exc}"))
        return results, None, None

    # 1. Exact key parity vs halo/competition:competition/submission.yaml
    tmpl_proc = _run_git(repo, ["show", "halo/competition:competition/submission.yaml"])
    if tmpl_proc.returncode != 0:
        results.append(
            CheckResult(
                "manifest_key_parity",
                "FAIL",
                f"Unable to read template from halo/competition: {tmpl_proc.stderr.strip()}",
            )
        )
    else:
        try:
            tmpl_data, _ = parse_yaml_with_meta(tmpl_proc.stdout)
        except YamlParseError as exc:
            results.append(CheckResult("manifest_key_parity", "FAIL", f"Template parse failed: {exc}"))
            tmpl_data = None

        if tmpl_data is not None:
            key_errors: list[str] = []

            def compare_keys(ref: Any, cur: Any, prefix: str = "") -> None:
                if not isinstance(ref, dict):
                    return
                if not isinstance(cur, dict):
                    key_errors.append(f"{prefix or '<root>'}: expected mapping, got {type(cur).__name__}")
                    return
                if prefix == "extra":
                    # User-defined keys allowed inside `extra`
                    return
                ref_keys = set(ref.keys())
                cur_keys = set(cur.keys())
                for missing in sorted(ref_keys - cur_keys):
                    key_errors.append(f"Missing required template key: {prefix + '.' if prefix else ''}{missing}")
                for added in sorted(cur_keys - ref_keys):
                    key_errors.append(f"Disallowed extra key outside 'extra': {prefix + '.' if prefix else ''}{added}")
                for k in sorted(ref_keys & cur_keys):
                    child = f"{prefix}.{k}" if prefix else k
                    compare_keys(ref[k], cur[k], child)

            compare_keys(tmpl_data, data)
            if key_errors:
                results.append(
                    CheckResult(
                        "manifest_key_parity",
                        "FAIL",
                        f"{len(key_errors)} key parity violation(s) vs halo/competition template",
                        key_errors,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "manifest_key_parity",
                        "PASS",
                        "Exact key parity with halo/competition:competition/submission.yaml (custom keys confined to 'extra')",
                    )
                )

    # 2. Strict field type & formatting validation
    type_errors: list[str] = []

    if data.get("schema") != 1 or isinstance(data.get("schema"), bool) or quote_map.get("schema"):
        type_errors.append(f"schema must be unquoted integer 1, got {data.get('schema')!r} (quoted={quote_map.get('schema')})")

    track = data.get("track")
    if not isinstance(track, str) or track not in VALID_TRACKS:
        type_errors.append(f"track must be one of {sorted(VALID_TRACKS)}, got {track!r}")

    partner_tracks = data.get("partner_tracks")
    if not isinstance(partner_tracks, list):
        type_errors.append(f"partner_tracks must be a list, got {type(partner_tracks).__name__}")
    else:
        for pt in partner_tracks:
            if not isinstance(pt, str) or pt not in VALID_PARTNER_TRACKS:
                type_errors.append(f"Invalid partner_tracks entry: {pt!r} (valid: {sorted(VALID_PARTNER_TRACKS)})")

    base_commit = data.get("base_commit")
    if not isinstance(base_commit, str) or not HEX40_RE.match(base_commit):
        type_errors.append(f"base_commit must be 40 lowercase hex chars, got {base_commit!r}")
        base_commit = None

    # Validate string fields
    for str_path in (
        "title",
        "description",
        "writeup",
        "notes",
        "limitations",
        "run.command",
        "run.config",
        "run.hardware",
        "result.metric",
        "result.unit",
        "result.conditions",
        "optimization.category",
        "optimization.dataset",
        "optimization.subset",
        "optimization.dataset_reason",
        "optimization.post",
        "finetune.checkpoint",
        "finetune.recipe",
        "finetune.command",
        "finetune.dataset",
        "finetune.dataset_code",
        "finetune.eval_command",
        "finetune.eval_data",
        "finetune.post",
        "partner.used",
        "partner.url",
        "partner.video",
    ):
        val = _get_nested(data, str_path)
        if val is not None and not isinstance(val, str):
            type_errors.append(f"{str_path} must be a string, got {type(val).__name__}: {val!r}")

    # Validate hardware enum if set
    hw = _get_nested(data, "run.hardware")
    if isinstance(hw, str) and hw and hw not in VALID_HARDWARE:
        type_errors.append(f"run.hardware must be one of {sorted(VALID_HARDWARE)}, got {hw!r}")

    # Validate optimization category if set
    opt_cat = _get_nested(data, "optimization.category")
    if isinstance(opt_cat, str) and opt_cat and opt_cat not in VALID_OPT_CATEGORIES:
        type_errors.append(f"optimization.category must be one of {sorted(VALID_OPT_CATEGORIES)}, got {opt_cat!r}")

    # Validate numeric fields MUST be unquoted numbers (or null when unset)
    for num_path, required_int in (
        ("run.gpus", True),
        ("run.minutes", False),
        ("result.baseline", False),
        ("result.value", False),
        ("result.repeats", True),
        ("result.seed", True),
    ):
        val = _get_nested(data, num_path)
        if val is not None:
            if quote_map.get(num_path, False):
                type_errors.append(f"{num_path} must be an UNQUOTED number, got quoted value {val!r}")
            elif not _is_number(val):
                type_errors.append(f"{num_path} must be numeric (or null), got {type(val).__name__}: {val!r}")
            elif required_int and not isinstance(val, int):
                type_errors.append(f"{num_path} must be an integer, got {val!r}")

    gpus = _get_nested(data, "run.gpus")
    if isinstance(gpus, int) and not isinstance(gpus, bool) and not (1 <= gpus <= 8):
        type_errors.append(f"run.gpus must be between 1 and 8, got {gpus}")

    # Validate result.points numeric unquoted values
    points = _get_nested(data, "result.points")
    if not isinstance(points, list):
        type_errors.append(f"result.points must be a list, got {type(points).__name__}")
    else:
        for idx, pt in enumerate(points):
            if not isinstance(pt, dict):
                type_errors.append(f"result.points[{idx}] must be a mapping, got {type(pt).__name__}")
                continue
            for num_k in ("baseline", "value"):
                if num_k in pt and pt[num_k] is not None:
                    p_key = f"result.points[{idx}].{num_k}"
                    if quote_map.get(p_key, False) or not _is_number(pt[num_k]):
                        type_errors.append(f"{p_key} must be an unquoted number, got {pt[num_k]!r}")

    # Validate list fields
    for list_path in (
        "finetune.generated_with",
        "trajectories",
        "builds_on",
        "artifacts",
        "agents",
    ):
        val = _get_nested(data, list_path)
        if not isinstance(val, list):
            type_errors.append(f"{list_path} must be a list, got {type(val).__name__}")

    # Validate final_review boolean
    final_review = data.get("final_review")
    if not isinstance(final_review, bool) or quote_map.get("final_review", False):
        type_errors.append(f"final_review must be an unquoted boolean (true/false), got {final_review!r}")

    # Validate `extra`: mapping whose EVERY value is a QUOTED string, with `model` present
    extra = data.get("extra")
    if not isinstance(extra, dict):
        type_errors.append(f"extra must be a mapping, got {type(extra).__name__}")
    else:
        if not extra.get("model"):
            type_errors.append("extra.model is required (must be the model's Hub ID as a quoted string)")
        for ek, ev in extra.items():
            e_path = f"extra.{ek}"
            if not isinstance(ev, str):
                type_errors.append(f"{e_path} must be a quoted string, got {type(ev).__name__}: {ev!r}")
            elif not quote_map.get(e_path, False):
                type_errors.append(f"{e_path} must be explicitly QUOTED in submission.yaml (AGENTS.md rule)")

    # Validate trajectories entries (must be repo path or https://huggingface.co/...)
    trajectories = data.get("trajectories")
    if isinstance(trajectories, list):
        for idx, entry in enumerate(trajectories):
            if not isinstance(entry, str) or not entry:
                type_errors.append(f"trajectories[{idx}] must be a non-empty string")
            elif entry.startswith("https://huggingface.co/"):
                pass
            else:
                t_path = repo / entry
                if not t_path.is_file():
                    type_errors.append(f"trajectories[{idx}] local file not found: {entry}")
                elif t_path.stat().st_size > MAX_SINGLE_FILE_BYTES:
                    type_errors.append(f"trajectories[{idx}] exceeds 10 MB; upload to HuggingFace instead: {entry}")

    if type_errors:
        results.append(
            CheckResult(
                "manifest_types_and_values",
                "FAIL",
                f"{len(type_errors)} schema/type violation(s) in submission.yaml",
                type_errors,
            )
        )
    else:
        results.append(
            CheckResult(
                "manifest_types_and_values",
                "PASS",
                f"All field types, unquoted numerics, and quoted extra values valid (track={track}, model={extra.get('model')})",
            )
        )

    # 3. Pre-final completeness advisory vs --final hard gate
    final_missing: list[str] = []
    if final_review is not True:
        final_missing.append("final_review is not true")
    for req_str in ("title", "description", "writeup", "run.command", "run.hardware", "result.metric", "result.unit", "result.conditions"):
        if not _get_nested(data, req_str):
            final_missing.append(f"{req_str} is empty")
    for req_num in ("run.minutes", "result.baseline", "result.value", "result.repeats", "result.seed"):
        if _get_nested(data, req_num) is None:
            final_missing.append(f"{req_num} is null")
    repeats = _get_nested(data, "result.repeats")
    if isinstance(repeats, int) and not isinstance(repeats, bool) and repeats < 3:
        final_missing.append(f"result.repeats is {repeats} (< 3 required for post-training / standard runs)")
    if isinstance(track, str) and track.startswith("ft-"):
        for ft_req in (
            "finetune.checkpoint",
            "finetune.recipe",
            "finetune.command",
            "finetune.dataset",
            "finetune.dataset_code",
            "finetune.eval_command",
            "finetune.eval_data",
            "finetune.post",
        ):
            if not _get_nested(data, ft_req):
                final_missing.append(f"{ft_req} is empty")
        ft_post = _get_nested(data, "finetune.post")
        if isinstance(ft_post, str) and ft_post and not X_POST_RE.match(ft_post):
            final_missing.append(f"finetune.post does not look like an X status URL: {ft_post}")
    if isinstance(partner_tracks, list) and partner_tracks:
        if not _get_nested(data, "partner.used"):
            final_missing.append("partner.used is empty while partner_tracks is non-empty")
        if not _get_nested(data, "partner.url"):
            final_missing.append("partner.url is empty while partner_tracks is non-empty")
    writeup_url = data.get("writeup")
    if isinstance(writeup_url, str) and writeup_url:
        if not (writeup_url.startswith("https://") and ("huggingface.co/spaces/" in writeup_url or ".hf.space" in writeup_url or "lovable." in writeup_url)):
            final_missing.append(f"writeup URL should be a public HuggingFace Space or Lovable URL: {writeup_url}")

    run_cmd = _get_nested(data, "run.command")
    if isinstance(run_cmd, str) and run_cmd:
        if run_cmd.lstrip().startswith("./"):
            final_missing.append("run.command invokes './...' directly; call via interpreter (e.g., 'bash ...' or 'python3 ...') per AGENTS.md")

    if final_missing:
        status = "FAIL" if final_mode else "WARN"
        label = "Final submission fields missing" if final_mode else "Pre-final mode: final-only fields not yet populated"
        results.append(CheckResult("manifest_final_fields", status, f"{label} ({len(final_missing)} item(s))", final_missing))
    else:
        results.append(CheckResult("manifest_final_fields", "PASS", "All final submission manifest fields populated"))

    return results, data, base_commit


def _get_nested(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def check_git_lineage(repo: Path, base_commit: str | None) -> CheckResult:
    """Verify base_commit is an ancestor of halo/competition and HEAD, and branch is not main."""
    issues: list[str] = []
    if not base_commit:
        return CheckResult("git_lineage", "FAIL", "Cannot verify git lineage without valid 40-char hex base_commit")

    branch = _run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    if branch == "main":
        issues.append("Current branch is 'main' — competition work must be on a branch descending from 'competition'")

    halo_ref = _run_git(repo, ["rev-parse", "--verify", "halo/competition"])
    if halo_ref.returncode != 0:
        issues.append("Remote ref 'halo/competition' not found (run `git fetch halo competition`)")
    else:
        anc_halo = _run_git(repo, ["merge-base", "--is-ancestor", base_commit, "halo/competition"])
        if anc_halo.returncode != 0:
            issues.append(f"base_commit {base_commit} is NOT an ancestor of halo/competition")

    anc_head = _run_git(repo, ["merge-base", "--is-ancestor", base_commit, "HEAD"])
    if anc_head.returncode != 0:
        issues.append(f"base_commit {base_commit} is NOT an ancestor of HEAD")

    halo_url = _run_git(repo, ["remote", "get-url", "halo"]).stdout.strip()
    if "whitecircle/halo" not in halo_url:
        issues.append(f"Remote 'halo' does not point to whitecircle/halo: {halo_url!r}")

    if issues:
        return CheckResult("git_lineage", "FAIL", f"{len(issues)} git lineage violation(s)", issues)
    return CheckResult(
        "git_lineage",
        "PASS",
        f"Branch '{branch}' descends from halo/competition via base_commit {base_commit[:12]}",
    )


def check_file_sizes(repo: Path, base_commit: str | None) -> CheckResult:
    """Enforce <10 MB per file and <100 MB total changed files + git history since base_commit."""
    oversized: list[str] = []
    seen_blobs: dict[str, tuple[int, str]] = {}

    # 1. Inspect every blob introduced in commits base_commit..HEAD
    if base_commit:
        rev_proc = _run_git(repo, ["rev-list", "--objects", f"{base_commit}..HEAD"])
        if rev_proc.returncode == 0 and rev_proc.stdout.strip():
            cat_proc = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname) %(rest)"],
                input=rev_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            for line in cat_proc.stdout.splitlines():
                parts = line.split(" ", 3)
                if len(parts) < 3 or parts[0] != "blob":
                    continue
                size = int(parts[1])
                oid = parts[2]
                path = parts[3] if len(parts) > 3 else "<unknown>"
                if oid not in seen_blobs:
                    seen_blobs[oid] = (size, path)
                if size > MAX_SINGLE_FILE_BYTES:
                    oversized.append(f"history blob {path} ({size / (1024 * 1024):.2f} MB > 10 MB)")

    total_bytes = sum(sz for sz, _ in seen_blobs.values())

    # 2. Inspect modified, staged, and untracked non-ignored files in working tree
    changed_wt_paths: set[str] = set()
    for git_args in (
        ["diff", "--name-only"],
        ["diff", "--cached", "--name-only"],
        ["ls-files", "--others", "--exclude-standard"],
    ):
        proc = _run_git(repo, git_args)
        if proc.returncode == 0:
            for p in proc.stdout.splitlines():
                if p.strip():
                    changed_wt_paths.add(p.strip())

    wt_bytes = 0
    for rel in sorted(changed_wt_paths):
        full = repo / rel
        if not full.exists() or full.is_symlink() or full.is_dir():
            continue
        sz = full.stat().st_size
        wt_bytes += sz
        if sz > MAX_SINGLE_FILE_BYTES:
            oversized.append(f"working tree {rel} ({sz / (1024 * 1024):.2f} MB > 10 MB)")

    combined_bytes = total_bytes + wt_bytes
    issues = list(oversized)
    if combined_bytes > MAX_TOTAL_CHANGED_BYTES:
        issues.append(
            f"Total changed files + history ({combined_bytes / (1024 * 1024):.2f} MB) exceeds 100 MB limit"
        )

    if issues:
        return CheckResult("file_size_limits", "FAIL", f"{len(issues)} size limit violation(s)", issues)
    return CheckResult(
        "file_size_limits",
        "PASS",
        f"Max file <= 10 MB; history+working-tree delta = {combined_bytes / (1024 * 1024):.2f} MB / 100.00 MB",
    )


def check_symlinks_and_submodules(repo: Path, base_commit: str | None) -> CheckResult:
    """Reject disallowed symlinks, git submodules, and nested .git directories."""
    violations: list[str] = []

    # 1. Check HEAD tree for symlinks (120000) and submodules (160000)
    tree_proc = _run_git(repo, ["ls-tree", "-r", "HEAD"])
    if tree_proc.returncode == 0:
        for line in tree_proc.stdout.splitlines():
            # Format: <mode> <type> <sha>\t<path>
            if "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            mode = meta.split(" ", 1)[0]
            if mode == "120000" and path not in ALLOWED_SYMLINKS:
                violations.append(f"Disallowed tracked symlink: {path}")
            elif mode == "160000":
                violations.append(f"Disallowed git submodule (gitlink): {path}")

    if (repo / ".gitmodules").exists():
        violations.append("Disallowed .gitmodules file present")

    # 2. Check untracked non-ignored files & working tree symlinks / nested .git
    # Use git status + walk skipping .git and ignored dirs
    untracked_proc = _run_git(repo, ["ls-files", "--others", "--exclude-standard"])
    for rel in untracked_proc.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        p = repo / rel
        if p.is_symlink() and rel not in ALLOWED_SYMLINKS:
            violations.append(f"Disallowed untracked symlink: {rel}")

    # Check staged symlinks / gitlinks
    stage_proc = _run_git(repo, ["ls-files", "--stage"])
    if stage_proc.returncode == 0:
        for line in stage_proc.stdout.splitlines():
            if "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            mode = meta.split(" ", 1)[0]
            if mode == "120000" and path not in ALLOWED_SYMLINKS:
                violations.append(f"Disallowed staged symlink: {path}")
            elif mode == "160000":
                violations.append(f"Disallowed staged submodule: {path}")

    # Check for vendored repos (nested .git directories) in tracked/untracked areas
    skip_dirs = {".git", ".venv", "venv", "node_modules", "checkpoints", "models", "out", "trajectories", "data"}
    for root, dirs, files in os.walk(repo, followlinks=False):
        rel_root = Path(root).relative_to(repo)
        # Check nested .git before pruning
        if rel_root != Path(".") and (".git" in dirs or ".git" in files):
            violations.append(f"Disallowed vendored repo (.git inside {rel_root.as_posix()})")
        # Prune ignored/heavy directories and check symlinks inside non-skipped dirs
        kept_dirs: list[str] = []
        for d in dirs:
            if d in skip_dirs:
                continue
            dp = Path(root) / d
            rel_d = dp.relative_to(repo).as_posix()
            if dp.is_symlink():
                if rel_d not in ALLOWED_SYMLINKS:
                    # Only flag if not gitignored
                    ign = _run_git(repo, ["check-ignore", "-q", rel_d])
                    if ign.returncode != 0:
                        violations.append(f"Disallowed directory symlink: {rel_d}")
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

    # Check history since base_commit for newly introduced symlinks/submodules
    if base_commit:
        hist_proc = _run_git(repo, ["log", "--raw", "--no-abbrev", "--pretty=format:", f"{base_commit}..HEAD"])
        if hist_proc.returncode == 0:
            for line in hist_proc.stdout.splitlines():
                if not line.startswith(":"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                modes = parts[0][1:].split(" ")
                new_mode = modes[1] if len(modes) > 1 else ""
                path = parts[-1]
                if new_mode == "120000" and path not in ALLOWED_SYMLINKS:
                    violations.append(f"Disallowed symlink introduced in history: {path}")
                elif new_mode == "160000":
                    violations.append(f"Disallowed submodule introduced in history: {path}")

    violations = sorted(set(violations))
    if violations:
        return CheckResult("symlinks_and_submodules", "FAIL", f"{len(violations)} symlink/submodule violation(s)", violations)
    return CheckResult(
        "symlinks_and_submodules",
        "PASS",
        "Zero disallowed symlinks (only .agents/skills and .claude/skills), zero submodules, zero nested .git",
    )


def _redact_match(s: str) -> str:
    if len(s) <= 8:
        return s[:2] + "***"
    return s[:4] + "***" + f"(len={len(s)})"


def _scan_text_for_secrets(text: str, source_label: str) -> list[str]:
    hits: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for pat_name, regex in SECRET_PATTERNS:
            for m in regex.finditer(line):
                hits.append(f"{source_label}:{line_no} [{pat_name}] {_redact_match(m.group(0))}")
    return hits


def check_secrets(repo: Path, base_commit: str | None) -> CheckResult:
    """Scan git history (since base_commit), staged/unstaged diffs, and untracked non-ignored files for secrets."""
    hits: list[str] = []

    def is_env_file(p: str) -> bool:
        name = Path(p).name
        return (name == ".env" or name.startswith(".env.")) and name != ".env.example"

    # 1. Check tracked, staged, and history paths for .env files
    for label, args in (
        ("tracked", ["ls-files"]),
        ("staged", ["diff", "--cached", "--name-only"]),
    ):
        proc = _run_git(repo, args)
        for p in proc.stdout.splitlines():
            p = p.strip()
            if p and is_env_file(p):
                hits.append(f"{label} secret file: {p}")

    if base_commit:
        hist_files = _run_git(repo, ["log", "--name-only", "--pretty=format:", f"{base_commit}..HEAD"])
        for p in hist_files.stdout.splitlines():
            p = p.strip()
            if p and is_env_file(p):
                hits.append(f"committed in history: {p}")

    # 2. Scan added lines in git history base_commit..HEAD, staged diff, unstaged diff
    diff_targets: list[tuple[str, list[str]]] = [
        ("git diff (unstaged)", ["diff", "--unified=0"]),
        ("git diff --cached (staged)", ["diff", "--cached", "--unified=0"]),
    ]
    if base_commit:
        diff_targets.append((f"git log {base_commit[:8]}..HEAD", ["log", "-p", "--unified=0", f"{base_commit}..HEAD"]))

    for label, args in diff_targets:
        proc = _run_git(repo, args)
        if proc.returncode != 0:
            continue
        cur_file = "<diff>"
        for raw_line in proc.stdout.splitlines():
            if raw_line.startswith("+++ b/"):
                cur_file = raw_line[6:]
                continue
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added = raw_line[1:]
                for pat_name, regex in SECRET_PATTERNS:
                    for m in regex.finditer(added):
                        hits.append(f"{label} ({cur_file}) [{pat_name}] {_redact_match(m.group(0))}")

    # 3. Scan untracked non-ignored text files (NEVER read gitignored .env!)
    untracked = _run_git(repo, ["ls-files", "--others", "--exclude-standard"])
    for rel in untracked.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        if is_env_file(rel):
            hits.append(f"untracked non-ignored env file: {rel}")
            continue
        full = repo / rel
        if not full.is_file() or full.is_symlink() or full.stat().st_size > MAX_SINGLE_FILE_BYTES:
            continue
        try:
            raw_bytes = full.read_bytes()
            if b"\x00" in raw_bytes[:4096]:
                continue  # skip binary files
            text = raw_bytes.decode("utf-8", errors="replace")
        except OSError:
            continue
        hits.extend(_scan_text_for_secrets(text, f"untracked:{rel}"))

    hits = sorted(set(hits))
    if hits:
        return CheckResult("secret_scan", "FAIL", f"Detected {len(hits)} potential secret(s)!", hits)

    note = ""
    if (repo / ".env").exists():
        ign = _run_git(repo, ["check-ignore", "-q", ".env"])
        if ign.returncode == 0:
            note = " (local .env is untracked and gitignored)"
    return CheckResult("secret_scan", "PASS", f"Zero secrets or tracked .env files in diffs, history, or untracked files{note}")


def check_protected_paths(repo: Path, base_commit: str | None) -> CheckResult:
    """Assert zero edits to pyproject.toml, uv.lock, and scripts/benchmarks/reference/."""
    touched: set[str] = set()

    def is_protected(path: str) -> bool:
        return path in PROTECTED_EXACT_PATHS or any(path.startswith(pref) for pref in PROTECTED_PREFIXES)

    cmds: list[list[str]] = [
        ["diff", "--name-only"],
        ["diff", "--cached", "--name-only"],
    ]
    if base_commit:
        cmds.append(["diff", "--name-only", base_commit, "HEAD"])
        cmds.append(["log", "--name-only", "--pretty=format:", f"{base_commit}..HEAD"])

    for cmd in cmds:
        proc = _run_git(repo, cmd)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                p = line.strip()
                if p and is_protected(p):
                    touched.add(p)

    if touched:
        return CheckResult(
            "protected_paths",
            "FAIL",
            f"Protected Halo paths modified ({len(touched)} file(s))",
            sorted(touched),
        )
    return CheckResult(
        "protected_paths",
        "PASS",
        "Zero edits to pyproject.toml, uv.lock, or scripts/benchmarks/reference/",
    )


def _strip_html_comments(md: str) -> str:
    return re.sub(r"<!--.*?-->", "", md, flags=re.DOTALL)


def _extract_section(md: str, heading: str) -> str:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s+|\Z)",
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(md)
    return m.group(1).strip() if m else ""


def check_submission_md(repo: Path, manifest: dict[str, Any] | None, final_mode: bool) -> CheckResult:
    """Verify competition/SUBMISSION.md length, Acknowledgment, track/model parity, and final completeness."""
    md_path = repo / "competition" / "SUBMISSION.md"
    if not md_path.is_file():
        return CheckResult("submission_md", "FAIL", f"Missing {md_path}")

    raw = md_path.read_text(encoding="utf-8")
    visible = _strip_html_comments(raw)
    non_empty_lines = [ln for ln in visible.splitlines() if ln.strip()]
    word_count = len(visible.split())

    errors: list[str] = []
    warnings: list[str] = []

    # <= 1 page heuristic (~<= 85 visible lines and <= 750 words)
    if len(non_empty_lines) > 100 or word_count > 850:
        errors.append(
            f"SUBMISSION.md exceeds 1-page limit ({len(non_empty_lines)} non-empty lines, {word_count} words)"
        )
    elif len(non_empty_lines) > 75 or word_count > 650:
        warnings.append(
            f"SUBMISSION.md is approaching 1-page limit ({len(non_empty_lines)} lines, {word_count} words)"
        )

    # Acknowledgment check
    ack_section = _extract_section(visible, "Acknowledgment")
    if not ack_section:
        errors.append("SUBMISSION.md Acknowledgment section is empty")
    else:
        if not re.search(r"@[A-Za-z0-9_-]+", ack_section):
            errors.append("SUBMISSION.md Acknowledgment is missing GitHub @handle")
        if not re.search(r"\b20\d{2}-\d{2}-\d{2}\b", ack_section):
            errors.append("SUBMISSION.md Acknowledgment is missing ISO date (YYYY-MM-DD)")

    # Track & extra.model parity
    track_section = _extract_section(visible, "Track")
    if manifest is not None:
        track = manifest.get("track")
        model = _get_nested(manifest, "extra.model")
        if isinstance(track, str) and track and track not in track_section:
            errors.append(f"SUBMISSION.md ## Track does not contain manifest track {track!r}")
        if isinstance(model, str) and model and model not in visible:
            errors.append(f"SUBMISSION.md does not contain manifest extra.model {model!r}")

    if "Branch of the public fork" not in track_section:
        warnings.append("SUBMISSION.md ## Track should explicitly name the branch of the public fork")

    # Prompt injection check on SUBMISSION.md and manifest
    for pat_name, regex in PROMPT_INJECTION_PATTERNS:
        if regex.search(raw):
            errors.append(f"SUBMISSION.md matched prompt-injection guardrail [{pat_name}]")

    if final_mode:
        for req_sec in ("What changed and why", "Result", "How to reproduce", "What it builds on", "Limits"):
            sec_text = _extract_section(visible, req_sec)
            if not sec_text:
                errors.append(f"SUBMISSION.md section '## {req_sec}' is empty in --final mode")
            elif req_sec == "How to reproduce":
                # Strip fenced code markers and comment-only placeholder lines
                cmd_lines = [
                    ln.strip()
                    for ln in sec_text.splitlines()
                    if ln.strip() and not ln.strip().startswith("```") and not ln.strip().startswith("#")
                ]
                if not cmd_lines:
                    errors.append("SUBMISSION.md section '## How to reproduce' has no runnable command")
        if re.search(r"\bTBD(?:_[A-Z0-9_]+)?\b|\bTODO\b", visible):
            errors.append("SUBMISSION.md still contains TBD/TODO placeholders in --final mode")

        # Cross-check decimal/percentage numbers in ## Result against submission.yaml
        if manifest is not None:
            result_sec = _extract_section(visible, "Result")
            manifest_nums: set[str] = set()

            def collect_nums(obj: Any) -> None:
                if isinstance(obj, bool):
                    return
                if isinstance(obj, (int, float)):
                    manifest_nums.add(f"{obj:g}")
                    manifest_nums.add(str(obj))
                elif isinstance(obj, str):
                    for m in re.findall(r"\b\d+(?:\.\d+)?\b", obj):
                        manifest_nums.add(m)
                elif isinstance(obj, list):
                    for it in obj:
                        collect_nums(it)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        collect_nums(v)

            collect_nums(manifest)
            # Check floating/percentage metrics reported in ## Result
            for num_str in re.findall(r"\b\d+\.\d+\b", result_sec):
                if num_str not in manifest_nums and f"{float(num_str):g}" not in manifest_nums:
                    errors.append(
                        f"SUBMISSION.md ## Result cites number {num_str} not found in submission.yaml"
                    )

    if errors:
        return CheckResult("submission_md", "FAIL", f"{len(errors)} SUBMISSION.md error(s)", errors + warnings)
    if warnings:
        return CheckResult("submission_md", "WARN", f"SUBMISSION.md passed with {len(warnings)} warning(s)", warnings)
    return CheckResult(
        "submission_md",
        "PASS",
        f"SUBMISSION.md valid ({len(non_empty_lines)} visible lines, {word_count} words, Acknowledgment & track/model verified)",
    )


def _normalize_hf_url(raw: str, kind: str) -> tuple[str, str | None]:
    """Normalize a HuggingFace repo ID or URL into (web_url, api_url)."""
    val = raw.strip()
    if val.startswith("http://") or val.startswith("https://"):
        parsed = urllib.parse.urlparse(val)
        parts = [p for p in parsed.path.split("/") if p]
        if parsed.netloc == "huggingface.co":
            if kind == "dataset" and len(parts) >= 3 and parts[0] == "datasets":
                repo_id = f"{parts[1]}/{parts[2]}"
                return val, f"https://huggingface.co/api/datasets/{repo_id}"
            if kind == "model" and len(parts) >= 2 and parts[0] not in ("datasets", "spaces"):
                repo_id = f"{parts[0]}/{parts[1]}"
                return val, f"https://huggingface.co/api/models/{repo_id}"
        return val, None
    # Treat as org/repo HF Hub ID
    if kind == "dataset":
        return f"https://huggingface.co/datasets/{val}", f"https://huggingface.co/api/datasets/{val}"
    return f"https://huggingface.co/{val}", f"https://huggingface.co/api/models/{val}"


def _http_check_public_200(url: str, timeout: float = 12.0, check_hf_public: bool = False) -> tuple[bool, str]:
    """Check unauthenticated HTTP 200 reachability of `url`."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "HaloCompetitionAuditor/1.0 (+https://github.com/whitecircle/halo)",
            "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            final_url = resp.geturl()
            body = resp.read(65536) if check_hf_public else b""
            if status != 200:
                return False, f"HTTP {status} for {url}"
            # Detect silent login redirects on HF Spaces / Lovable
            if any(tok in final_url.lower() for tok in ("/login", "/signin", "accounts.google")):
                return False, f"Redirected to login page ({final_url})"
            if check_hf_public:
                try:
                    meta = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(meta, dict) and meta.get("private") is True:
                        return False, f"HuggingFace repo is marked private ({url})"
                except json.JSONDecodeError:
                    pass
            return True, f"HTTP 200 ({final_url})"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code} for {url}"
    except Exception as exc:
        return False, f"Request failed for {url}: {exc}"


def check_public_urls(manifest: dict[str, Any], no_network: bool) -> CheckResult:
    """In --final mode, verify unauthenticated HTTP 200 reachability of all public submission links."""
    if no_network:
        return CheckResult("public_url_reachability", "WARN", "Skipped network reachability checks (--no-network)")

    failures: list[str] = []
    verified: list[str] = []

    writeup = manifest.get("writeup")
    if isinstance(writeup, str) and writeup:
        ok, msg = _http_check_public_200(writeup)
        (verified if ok else failures).append(f"writeup: {msg}")
    else:
        failures.append("writeup: empty URL")

    track = manifest.get("track", "")
    if isinstance(track, str) and track.startswith("ft-"):
        # Checkpoint on HuggingFace
        ckpt = _get_nested(manifest, "finetune.checkpoint")
        if isinstance(ckpt, str) and ckpt:
            web_url, api_url = _normalize_hf_url(ckpt, "model")
            ok_w, msg_w = _http_check_public_200(web_url)
            (verified if ok_w else failures).append(f"finetune.checkpoint (web): {msg_w}")
            if api_url:
                ok_a, msg_a = _http_check_public_200(api_url, check_hf_public=True)
                (verified if ok_a else failures).append(f"finetune.checkpoint (HF API): {msg_a}")
        else:
            failures.append("finetune.checkpoint: empty")

        # Dataset on HuggingFace
        ds = _get_nested(manifest, "finetune.dataset")
        if isinstance(ds, str) and ds:
            web_url, api_url = _normalize_hf_url(ds, "dataset")
            ok_w, msg_w = _http_check_public_200(web_url)
            (verified if ok_w else failures).append(f"finetune.dataset (web): {msg_w}")
            if api_url:
                ok_a, msg_a = _http_check_public_200(api_url, check_hf_public=True)
                (verified if ok_a else failures).append(f"finetune.dataset (HF API): {msg_a}")
        else:
            failures.append("finetune.dataset: empty")

        # X Post
        post = _get_nested(manifest, "finetune.post")
        if isinstance(post, str) and post:
            ok_p, msg_p = _http_check_public_200(post)
            if not ok_p and ("x.com/" in post or "twitter.com/" in post):
                # X frequently blocks non-browser GET with 403/429; verify via public oEmbed endpoint
                oembed = "https://publish.twitter.com/oembed?url=" + urllib.parse.quote(post, safe="")
                ok_o, msg_o = _http_check_public_200(oembed)
                if ok_o:
                    ok_p, msg_p = True, f"Public X post verified via oEmbed ({msg_o})"
                else:
                    msg_p = f"{msg_p}; oEmbed fallback also failed ({msg_o})"
            (verified if ok_p else failures).append(f"finetune.post: {msg_p}")
        else:
            failures.append("finetune.post: empty")

    # Optional HF trajectory URLs
    trajectories = manifest.get("trajectories")
    if isinstance(trajectories, list):
        for idx, t in enumerate(trajectories):
            if isinstance(t, str) and t.startswith("https://huggingface.co/"):
                ok_t, msg_t = _http_check_public_200(t)
                (verified if ok_t else failures).append(f"trajectories[{idx}]: {msg_t}")

    if failures:
        return CheckResult(
            "public_url_reachability",
            "FAIL",
            f"{len(failures)} public reachability failure(s)",
            failures + [f"OK: {v}" for v in verified],
        )
    return CheckResult(
        "public_url_reachability",
        "PASS",
        f"All {len(verified)} public submission URL(s) returned unauthenticated HTTP 200",
        verified,
    )


def check_prompt_injection_files(repo: Path) -> CheckResult:
    """Scan competition/ text files for inadvertent prompt-injection phrasing."""
    comp_dir = repo / "competition"
    hits: list[str] = []
    if comp_dir.is_dir():
        for path in sorted(comp_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.name == "audit_submission.py":
                continue
            if path.suffix.lower() not in {".md", ".yaml", ".yml", ".txt", ".html", ".json"}:
                continue
            if path.stat().st_size > 2 * 1024 * 1024:
                continue
            try:
                txt = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for pat_name, regex in PROMPT_INJECTION_PATTERNS:
                if regex.search(txt):
                    hits.append(f"{path.relative_to(repo).as_posix()} [{pat_name}]")
    if hits:
        return CheckResult("prompt_injection_scan", "FAIL", f"Matched {len(hits)} prohibited phrase(s)", hits)
    return CheckResult("prompt_injection_scan", "PASS", "Zero reviewer-steering / prompt-injection phrases found")


# ---------------------------------------------------------------------------
# Main runner & report formatting
# ---------------------------------------------------------------------------


def run_audit(repo: Path, final_mode: bool = False, no_network: bool = False) -> list[CheckResult]:
    checks: list[CheckResult] = []
    manifest_checks, manifest, base_commit = check_manifest(repo, final_mode=final_mode)
    checks.extend(manifest_checks)
    checks.append(check_git_lineage(repo, base_commit))
    checks.append(check_file_sizes(repo, base_commit))
    checks.append(check_symlinks_and_submodules(repo, base_commit))
    checks.append(check_secrets(repo, base_commit))
    checks.append(check_protected_paths(repo, base_commit))
    checks.append(check_submission_md(repo, manifest, final_mode=final_mode))
    checks.append(check_prompt_injection_files(repo))
    if final_mode and manifest is not None:
        checks.append(check_public_urls(manifest, no_network=no_network))
    return checks


def _detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    # Walk up from cwd or script path to find .git + competition/submission.yaml
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if (candidate / "competition" / "submission.yaml").is_file() and (candidate / ".git").exists():
                return candidate
    return Path.cwd().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Halo Competition pre-submission compliance auditor")
    parser.add_argument("--repo-root", default=None, help="Path to halo-private / halo checkout")
    parser.add_argument(
        "--final",
        action="store_true",
        help="Enforce final-submission gates (final_review=true, non-empty URLs, HTTP 200 reachability)",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Skip HTTP reachability checks in --final mode (for offline testing)",
    )
    parser.add_argument("--strict", action="store_true", help="Treat WARN as non-zero exit")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    repo = _detect_repo_root(args.repo_root)
    checks = run_audit(repo, final_mode=args.final, no_network=args.no_network)

    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_warn = sum(1 for c in checks if c.status == "WARN")
    n_fail = sum(1 for c in checks if c.status == "FAIL")

    if args.as_json:
        payload = {
            "repo_root": str(repo),
            "mode": "final" if args.final else "pre-final",
            "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail},
            "checks": [dataclasses.asdict(c) for c in checks],
        }
        print(json.dumps(payload, indent=2))
    else:
        mode_lbl = "FINAL GATE" if args.final else "PRE-FINAL AUDIT"
        print(f"=== Halo Competition Compliance Auditor ({mode_lbl}) ===")
        print(f"Repo: {repo}")
        print()
        for c in checks:
            print(f"[{c.status:4s}] {c.name}: {c.detail}")
            for item in c.items:
                print(f"       - {item}")
        print()
        print(f"Summary: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")

    if n_fail > 0:
        return 1
    if args.strict and n_warn > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
