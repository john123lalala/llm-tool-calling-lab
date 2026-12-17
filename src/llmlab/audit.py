"""Checks of argument values against xLAM's declared (Python-style) parameter types."""

from __future__ import annotations

from typing import Any


def base_type(type_str: str) -> str:
    return type_str.split(",")[0].strip()


def type_check(declared: str, v: Any) -> str:
    """'ok', 'mismatch', 'int_for_float' or 'unchecked'."""
    b = base_type(declared)
    if b == "str":
        return "ok" if isinstance(v, str) else "mismatch"
    if b == "int":
        return "ok" if isinstance(v, int) and not isinstance(v, bool) else "mismatch"
    if b == "float":
        if isinstance(v, float):
            return "ok"
        return "int_for_float" if isinstance(v, int) and not isinstance(v, bool) else "mismatch"
    if b == "bool":
        return "ok" if isinstance(v, bool) else "mismatch"
    if b.startswith(("List", "Tuple")) or b in ("list", "set"):
        return "ok" if isinstance(v, list) else "mismatch"
    if b in ("Dict", "dict"):
        return "ok" if isinstance(v, dict) else "mismatch"
    return "unchecked"


def flat_params(tool: dict) -> dict | None:
    p = tool.get("parameters")
    return p if isinstance(p, dict) and "properties" not in p else None


def is_optional(spec: dict) -> bool:
    return "optional" in str(spec.get("type", "")) or "default" in spec
