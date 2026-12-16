"""Scoring for function-calling outputs.

Definitions (applied identically to predictions and gold):

- JSON validity: the output parses and is a list of objects, each with a string "name" and an
  object "arguments". The only repair is stripping one outer markdown code fence.
- Tool selection accuracy: the multiset of predicted tool names equals the gold multiset.
- Argument exact match (strict): the multiset of normalized calls equals the gold multiset.
  Call order is ignored. Normalization: bool is checked first (True != 1, False != 0); int and
  float compare by exact numeric value (5 == 5.0); strings are stripped of surrounding
  whitespace and stay case sensitive; strings are never cast to numbers ("5" != 5); dict key
  order is ignored; list order matters.
- Argument exact match (lenient): like strict, but on both sides an argument whose normalized
  value equals the tool's declared "default" is dropped first (explicit default == omitted).
  null is NOT treated as omitted.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from fractions import Fraction
from typing import Any

import numpy as np

_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n?\s*```\s*$", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


# ---------------------------------------------------------------- parsing


def strip_code_fence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text


def parse_json_output(text: str) -> Any | None:
    """Parse a plain-JSON answer. Returns the parsed object, or None if it does not parse."""
    try:
        return json.loads(strip_code_fence(text).strip())
    except (json.JSONDecodeError, ValueError):
        return None


def parse_tool_call_output(text: str) -> Any | None:
    """Parse Qwen native output: one or more <tool_call>{json}</tool_call> blocks.
    Returns a list of the parsed bodies, or None if there are none or any body fails to parse."""
    bodies = _TOOL_CALL.findall(text)
    if not bodies:
        return None
    out = []
    for b in bodies:
        try:
            out.append(json.loads(b))
        except (json.JSONDecodeError, ValueError):
            return None
    return out


def parse_output(text: str, fmt: str) -> Any | None:
    if fmt == "json":
        return parse_json_output(text)
    if fmt == "tool_call":
        return parse_tool_call_output(text)
    raise ValueError(f"unknown output format {fmt!r}")


def is_valid_shape(obj: Any) -> bool:
    if not isinstance(obj, list):
        return False
    return all(
        isinstance(c, dict)
        and isinstance(c.get("name"), str)
        and isinstance(c.get("arguments"), dict)
        for c in obj
    )


# ---------------------------------------------------------------- normalization


def normalize_value(v: Any) -> Any:
    """Map a JSON value to a hashable canonical form. bool is checked before numbers."""
    if isinstance(v, bool):
        return ("bool", v)
    if v is None:
        return ("null",)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and not math.isfinite(v):
            return ("float", repr(v))
        return ("num", Fraction(v))
    if isinstance(v, str):
        return ("str", v.strip())
    if isinstance(v, (list, tuple)):
        return ("list", tuple(normalize_value(x) for x in v))
    if isinstance(v, dict):
        return ("dict", frozenset((str(k), normalize_value(x)) for k, x in v.items()))
    return ("other", repr(v))


def tool_defaults(tools: list[dict]) -> dict[str, dict[str, Any]]:
    """{tool_name: {param: normalized default}} for params that declare a default."""
    out: dict[str, dict[str, Any]] = {}
    for t in tools:
        params = t.get("parameters")
        if not isinstance(params, dict) or "properties" in params:
            continue
        out[t.get("name")] = {
            k: normalize_value(spec["default"])
            for k, spec in params.items()
            if isinstance(spec, dict) and "default" in spec
        }
    return out


def canonical_call(call: dict, defaults: dict[str, dict[str, Any]] | None = None) -> tuple:
    args = {k: normalize_value(v) for k, v in call["arguments"].items()}
    if defaults is not None:
        d = defaults.get(call["name"], {})
        args = {k: v for k, v in args.items() if not (k in d and d[k] == v)}
    return (call["name"], frozenset(args.items()))


# ---------------------------------------------------------------- per-example scoring


def call_count_bucket(n: int) -> str:
    return "3+" if n >= 3 else str(n)


def score_example(pred: Any, gold: list[dict], tools: list[dict]) -> dict[str, bool]:
    """Score one parsed prediction (output of parse_output) against gold calls."""
    valid = is_valid_shape(pred)
    if not valid:
        return {"json_valid": False, "tool_selection": False, "arg_exact": False,
                "arg_exact_lenient": False}  # fmt: skip
    sel = Counter(c["name"] for c in pred) == Counter(c["name"] for c in gold)
    strict = Counter(canonical_call(c) for c in pred) == Counter(canonical_call(c) for c in gold)
    d = tool_defaults(tools)
    lenient = Counter(canonical_call(c, d) for c in pred) == Counter(
        canonical_call(c, d) for c in gold
    )
    return {"json_valid": True, "tool_selection": sel, "arg_exact": strict,
            "arg_exact_lenient": lenient}  # fmt: skip


# ---------------------------------------------------------------- aggregation

METRICS = ("json_valid", "tool_selection", "arg_exact", "arg_exact_lenient")


def bootstrap_ci(
    values: list[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Mean with a percentile bootstrap confidence interval."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"n": n, "mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def aggregate(scored: list[dict], n_boot: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """scored: dicts with METRICS bools and 'n_gold_calls'. Returns overall and per bucket."""
    groups: dict[str, list[dict]] = {"all": scored}
    for b in ("1", "2", "3+"):
        groups[f"calls_{b}"] = [s for s in scored if call_count_bucket(s["n_gold_calls"]) == b]
    return {
        g: {m: bootstrap_ci([float(s[m]) for s in rows], n_boot, seed) for m in METRICS}
        for g, rows in groups.items()
    }


# ---------------------------------------------------------------- post-hoc diagnostic
# Added after seeing val smoke-test outputs. NOT a pre-registered metric; never in main tables.

POSTHOC_NOTE = (
    "Post-hoc diagnostic, NOT a pre-registered metric: outputs that are not a valid list of "
    "calls but start with '{' and parse after wrapping in '[ ]' are repaired before scoring."
)


def posthoc_wrap_brackets(text: str) -> tuple[Any | None, bool]:
    """Returns (parsed, repaired). If the output is not already a valid list of calls, a bare
    object or a comma-separated run of objects is wrapped in [ ] if that makes it parse."""
    parsed = parse_json_output(text)
    if is_valid_shape(parsed):
        return parsed, False
    body = strip_code_fence(text).strip()
    if not body.startswith("{"):
        return None, False
    try:
        return json.loads("[" + body + "]"), True
    except (json.JSONDecodeError, ValueError):
        return None, False
