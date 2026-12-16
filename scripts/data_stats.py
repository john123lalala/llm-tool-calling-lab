"""Audit gold labels against tool declarations. Reports only; never changes labels.

Usage: python scripts/data_stats.py [--out results/data_stats.json]
"""

import argparse
import json
from collections import Counter

from llmlab.data import load_rows, load_splits
from llmlab.metrics import canonical_call, normalize_value, tool_defaults
from llmlab.provenance import provenance


def base_type(type_str: str) -> str:
    return type_str.split(",")[0].strip()


def type_check(declared: str, v) -> str:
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


def audit(rows: list[dict]) -> dict:
    c = Counter()
    mismatch_pairs = Counter()
    by_type = Counter()
    for r in rows:
        specs = {}
        for t in r["tools"]:
            p = t.get("parameters")
            specs[t["name"]] = p if isinstance(p, dict) and "properties" not in p else None
        ex_flags = set()
        for call in r["answers"]:
            c["calls"] += 1
            spec = specs.get(call["name"], "missing")
            if spec == "missing":
                c["calls_unknown_tool"] += 1
                ex_flags.add("unknown_tool")
                continue
            if spec is None:
                c["calls_nonflat_schema"] += 1
                continue
            args = call["arguments"]
            for k, v in args.items():
                c["args"] += 1
                if k not in spec:
                    c["args_undeclared"] += 1
                    ex_flags.add("undeclared_arg")
                    continue
                s = spec[k]
                if v is None:
                    c["args_null"] += 1
                    ex_flags.add("null")
                if "default" in s and normalize_value(s["default"]) == normalize_value(v):
                    c["args_equal_declared_default"] += 1
                    ex_flags.add("explicit_default")
                tc = type_check(str(s.get("type", "")), v)
                c[f"type_{tc}"] += 1
                by_type[(base_type(str(s.get("type", ""))), tc)] += 1
                if tc == "mismatch":
                    mismatch_pairs[(str(s.get("type")), type(v).__name__)] += 1
                    ex_flags.add("type_mismatch")
            for k, s in spec.items():
                if k in args:
                    continue
                optional = "optional" in str(s.get("type", ""))
                if optional:
                    c["optional_params_omitted"] += 1
                elif "default" in s:
                    c["required_with_default_omitted"] += 1
                    ex_flags.add("required_with_default_omitted")
                else:
                    c["required_no_default_omitted"] += 1
                    ex_flags.add("required_no_default_omitted")
        d = tool_defaults(r["tools"])
        strict = Counter(canonical_call(x) for x in r["answers"])
        lenient = Counter(canonical_call(x, d) for x in r["answers"])
        if strict != lenient:
            ex_flags.add("gold_changes_under_lenient")
        for f in ex_flags:
            c[f"examples_with_{f}"] += 1
    checked = sum(c[f"type_{k}"] for k in ("ok", "mismatch", "int_for_float"))
    return {
        "n_examples": len(rows),
        "counts": dict(sorted(c.items())),
        "type_mismatch_rate_of_checked_args": c["type_mismatch"] / checked if checked else None,
        "int_for_float_rate_of_checked_args": c["type_int_for_float"] / checked
        if checked
        else None,
        "top_type_mismatches": [
            {"declared": d, "gold_value_type": g, "count": n}
            for (d, g), n in mismatch_pairs.most_common(15)
        ],
        "by_declared_base_type": {
            f"{b}|{tc}": n for (b, tc), n in sorted(by_type.items(), key=lambda x: -x[1])[:30]
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/data_stats.json")
    args = ap.parse_args()
    rows = load_rows()
    splits = load_splits()
    result = {
        "provenance": provenance(),
        "note": "Audit only. Labels are never modified.",
        "all": audit(list(rows.values())),
        "test": audit([rows[i] for i in splits["test"]]),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    for name in ("all", "test"):
        a = result[name]
        print(name, a["n_examples"], json.dumps(a["counts"]))
        print("  mismatch rate", round(a["type_mismatch_rate_of_checked_args"], 4),
              "int_for_float", round(a["int_for_float_rate_of_checked_args"], 4))  # fmt: skip
    print("top mismatches (all):", result["all"]["top_type_mismatches"][:8])


if __name__ == "__main__":
    main()
