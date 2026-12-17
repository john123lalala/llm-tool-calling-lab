"""Classify the fine-tuned model's test failures (no new model runs).

Usage:
  python scripts/error_analysis.py results/test_Qwen2.5-0.5B-Instruct_native.json \
      results/test_r16_full_e1_step3647_native.json --out results/error_analysis_test_lora.json

Groups: all strict failures of B; "regressions" (A strict-correct, B wrong); "both_wrong".
Rules are deterministic; see classify().
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter

from llmlab.audit import flat_params, is_optional, type_check
from llmlab.data import load_rows
from llmlab.metrics import is_valid_shape, normalize_value, parse_output
from llmlab.provenance import provenance

# Arg-level reasons, most serious first; an example's primary reason is its first one here.
REASON_ORDER = [
    "invalid_output",
    "wrong_call_count",
    "wrong_tool",
    "number_value_wrong",
    "string_value_wrong",
    "other_value_wrong",
    "type_str_vs_number",
    "null_vs_value",
    "type_other",
    "omitted_required",
    "extra_undeclared_arg",
    "extra_arg_nondefault",
    "list_order",
    "string_case",
    "omitted_optional_or_default",
    "extra_explicit_default",
]


_PLACEHOLDER = re.compile(r"^\s*<[^<>]+>\s*$")


def in_query(v, query: str) -> bool | None:
    """Whether a scalar gold value appears verbatim (case-insensitive) in the query."""
    if isinstance(v, bool) or v is None or isinstance(v, (list, dict)):
        return None
    text = v.strip() if isinstance(v, str) else repr(v)
    if isinstance(v, float) and v.is_integer():
        text = str(int(v))
    return bool(text) and text.casefold() in query.casefold()


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def value_reason(g, p) -> str:
    if g is None or p is None:
        return "null_vs_value"
    if (isinstance(g, str) and _num(p)) or (_num(g) and isinstance(p, str)):
        s, n = (g, p) if isinstance(g, str) else (p, g)
        try:
            if float(s.strip()) == float(n):
                return "type_str_vs_number"
        except ValueError:
            pass
        return "type_other"
    if _num(g) and _num(p):
        return "number_value_wrong"
    if isinstance(g, str) and isinstance(p, str):
        return (
            "string_case" if g.strip().casefold() == p.strip().casefold() else "string_value_wrong"
        )
    if isinstance(g, list) and isinstance(p, list):
        key = lambda xs: sorted(repr(normalize_value(x)) for x in xs)  # noqa: E731
        return "list_order" if key(g) == key(p) else "other_value_wrong"
    if type(g) is not type(p):
        return "type_other"
    return "other_value_wrong"


def call_diffs(pc: dict, gc: dict, spec: dict | None) -> list[dict]:
    spec = spec or {}
    out = []
    pa, ga = pc["arguments"], gc["arguments"]
    for k in ga.keys() - pa.keys():
        s = spec.get(k, {})
        r = "omitted_optional_or_default" if is_optional(s) else "omitted_required"
        out.append({"reason": r, "arg": k, "gold": ga[k]})
    for k in pa.keys() - ga.keys():
        if k not in spec:
            r = "extra_undeclared_arg"
        elif "default" in spec[k] and normalize_value(spec[k]["default"]) == normalize_value(pa[k]):
            r = "extra_explicit_default"
        else:
            r = "extra_arg_nondefault"
        out.append({"reason": r, "arg": k, "pred": pa[k]})
    for k in pa.keys() & ga.keys():
        if normalize_value(pa[k]) == normalize_value(ga[k]):
            continue
        d = {"reason": value_reason(ga[k], pa[k]), "arg": k, "gold": ga[k], "pred": pa[k]}
        if k in spec:
            declared = str(spec[k].get("type", ""))
            d["gold_type"] = type_check(declared, ga[k])
            d["pred_type"] = type_check(declared, pa[k])
        out.append(d)
    return out


def align(preds: list[dict], golds: list[dict], spec: dict | None) -> list[dict]:
    """Pair same-name calls to minimize the number of argument differences."""
    if len(preds) > 6:
        return [d for p, g in zip(preds, golds, strict=True) for d in call_diffs(p, g, spec)]
    best = None
    for perm in itertools.permutations(preds):
        diffs = [d for p, g in zip(perm, golds, strict=True) for d in call_diffs(p, g, spec)]
        if best is None or len(diffs) < len(best):
            best = diffs
    return best


def gold_flags(row: dict) -> list[str]:
    specs = {t["name"]: flat_params(t) for t in row["tools"]}
    flags = set()
    for c in row["answers"]:
        spec = specs.get(c["name"])
        if spec is None:
            continue
        for k, v in c["arguments"].items():
            if k not in spec:
                flags.add("gold_undeclared_arg")
            elif type_check(str(spec[k].get("type", "")), v) == "mismatch":
                flags.add("gold_type_mismatch")
        for k, s in spec.items():
            if k not in c["arguments"] and not is_optional(s):
                flags.add("gold_omits_required")
    return sorted(flags)


def classify(pred, row: dict) -> dict:
    gold = row["answers"]
    if not is_valid_shape(pred):
        return {"primary": "invalid_output", "reasons": ["invalid_output"], "diffs": []}
    if len(pred) != len(gold):
        return {"primary": "wrong_call_count", "reasons": ["wrong_call_count"], "diffs": [],
                "n_pred": len(pred), "n_gold": len(gold)}  # fmt: skip
    if Counter(c["name"] for c in pred) != Counter(c["name"] for c in gold):
        return {"primary": "wrong_tool", "reasons": ["wrong_tool"], "diffs": []}
    specs = {t["name"]: flat_params(t) for t in row["tools"]}
    diffs = []
    for name in sorted({c["name"] for c in gold}):
        ps = [c for c in pred if c["name"] == name]
        gs = [c for c in gold if c["name"] == name]
        diffs += align(ps, gs, specs.get(name))
    for d in diffs:
        if "gold" in d:
            d["gold_in_query"] = in_query(d["gold"], row["query"])
            d["gold_placeholder"] = isinstance(d["gold"], str) and bool(
                _PLACEHOLDER.match(d["gold"])
            )
    reasons = sorted({d["reason"] for d in diffs}, key=REASON_ORDER.index)
    return {"primary": reasons[0] if reasons else "unexplained", "reasons": reasons, "diffs": diffs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="reference system results (e.g. base native)")
    ap.add_argument("b", help="system whose failures are analyzed (e.g. LoRA)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples-per-class", type=int, default=3)
    args = ap.parse_args()
    A, B = json.load(open(args.a)), json.load(open(args.b))
    ea = {r["id"]: r for r in A["per_example"]}
    eb = {r["id"]: r for r in B["per_example"]}
    pred_path = args.b.replace("results/", "results/preds/").replace(".json", ".jsonl")
    outputs = {json.loads(line)["id"]: json.loads(line)["output"] for line in open(pred_path)}
    fmt = B["config"]["output_format"]
    rows = load_rows()

    items = []
    for i, r in eb.items():
        if r["arg_exact"]:
            continue
        pred = parse_output(outputs[i], fmt)
        c = classify(pred, rows[i])
        gf = gold_flags(rows[i])
        at_gold_type = any(
            d.get("gold_type") == "mismatch" and d.get("pred_type") in ("ok", "int_for_float")
            for d in c["diffs"]
        )
        items.append({
            "id": i,
            "group": "regression" if ea[i]["arg_exact"] else "both_wrong",
            "n_gold_calls": r["n_gold_calls"],
            "lenient_correct": r["arg_exact_lenient"],
            **c,
            "gold_flags": gf,
            "diff_at_gold_type_mismatch": at_gold_type,
            "query": rows[i]["query"],
            "gold": rows[i]["answers"],
            "pred": pred,
        })  # fmt: skip

    def value_split(sel: list[dict]) -> dict:
        """For the primary diff of each example: is the gold value in the query / a placeholder?"""
        out = Counter()
        for x in sel:
            d = next((d for d in x["diffs"] if d["reason"] == x["primary"]), None)
            if d is None or "gold" not in d:
                continue
            if d.get("gold_placeholder"):
                tag = "gold_placeholder"
            elif d.get("gold_in_query") is None:
                tag = "not_scalar"
            else:
                tag = "gold_in_query" if d["gold_in_query"] else "gold_not_in_query"
            out[f"{x['primary']}|{tag}"] += 1
        return dict(sorted(out.items()))

    def summarize(sel: list[dict]) -> dict:
        return {
            "primary_by_gold_in_query": value_split(sel),
            "n": len(sel),
            "primary": dict(Counter(x["primary"] for x in sel).most_common()),
            "any_reason": dict(Counter(r for x in sel for r in x["reasons"]).most_common()),
            "lenient_correct": sum(x["lenient_correct"] for x in sel),
            "with_gold_flag": sum(bool(x["gold_flags"]) for x in sel),
            "gold_flags": dict(Counter(f for x in sel for f in x["gold_flags"]).most_common()),
            "diff_at_gold_type_mismatch": sum(x["diff_at_gold_type_mismatch"] for x in sel),
            "by_n_gold_calls": dict(
                Counter(("3+" if x["n_gold_calls"] >= 3 else str(x["n_gold_calls"])) for x in sel)
            ),
        }

    groups = {
        "all_failures": items,
        "regressions": [x for x in items if x["group"] == "regression"],
        "both_wrong": [x for x in items if x["group"] == "both_wrong"],
    }
    examples = {}
    for cls in REASON_ORDER + ["unexplained"]:
        sel = [x for x in sorted(items, key=lambda x: x["id"]) if x["primary"] == cls]
        if sel:
            examples[cls] = [
                {k: x[k] for k in ("id", "group", "query", "gold", "pred", "diffs", "gold_flags")}
                for x in sel[: args.examples_per_class]
            ]
    result = {
        "provenance": provenance(),
        "a": A["name"],
        "b": B["name"],
        "rules": "deterministic; primary reason = first of REASON_ORDER present",
        "reason_order": REASON_ORDER,
        "summary": {g: summarize(v) for g, v in groups.items()},
        "examples": examples,
        "per_example": [
            {
                k: x[k]
                for k in (
                    "id",
                    "group",
                    "primary",
                    "reasons",
                    "gold_flags",
                    "diff_at_gold_type_mismatch",
                    "lenient_correct",
                )
            }
            for x in items
        ],  # fmt: skip
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    for g, s in result["summary"].items():
        print(g, json.dumps({k: s[k] for k in ("n", "primary", "with_gold_flag",
              "diff_at_gold_type_mismatch", "lenient_correct")}))  # fmt: skip


if __name__ == "__main__":
    main()
