"""Render the error analysis JSON as Markdown for RESULTS.md.

Usage: python scripts/error_table.py results/error_analysis_test_lora.json
"""

import json
import sys

FAMILY = {
    "invalid_output": "structure",
    "wrong_call_count": "structure",
    "wrong_tool": "structure",
    "number_value_wrong": "argument value",
    "string_value_wrong": "argument value",
    "other_value_wrong": "argument value",
    "type_str_vs_number": "type / format",
    "null_vs_value": "type / format",
    "type_other": "type / format",
    "string_case": "type / format",
    "list_order": "type / format",
    "omitted_required": "required argument",
    "extra_undeclared_arg": "undeclared argument",
    "extra_arg_nondefault": "optional / default argument",
    "omitted_optional_or_default": "optional / default argument",
    "extra_explicit_default": "optional / default argument",
}
GROUPS = ("all_failures", "regressions", "both_wrong")


def short(v, n=60) -> str:
    t = json.dumps(v, ensure_ascii=False)
    t = t if len(t) <= n else t[: n - 1] + "…"
    return t.replace("|", "\\|")


def main() -> None:
    d = json.load(open(sys.argv[1]))
    S = d["summary"]
    out = ["| family | primary reason | all failures | regressions | both wrong |",
           "|---|---|---|---|---|"]  # fmt: skip
    for r in d["reason_order"] + ["unexplained"]:
        counts = [S[g]["primary"].get(r, 0) for g in GROUPS]
        if any(counts):
            out.append(f"| {FAMILY.get(r, '-')} | {r} | " + " | ".join(map(str, counts)) + " |")
    out.append("| | **total** | " + " | ".join(str(S[g]["n"]) for g in GROUPS) + " |")
    out += ["", "| | all failures | regressions | both wrong |", "|---|---|---|---|"]
    for k, label in (("lenient_correct", "correct under the lenient metric"),
                     ("with_gold_flag", "gold has a flag (type mismatch, omitted required, "
                      "undeclared arg)"),
                     ("diff_at_gold_type_mismatch", "difference sits exactly where gold's type "
                      "disagrees with the declaration and the prediction's agrees")):  # fmt: skip
        out.append(f"| {label} | " + " | ".join(str(S[g][k]) for g in GROUPS) + " |")
    for g in GROUPS:
        calls = S[g]["by_n_gold_calls"]
        out.append(
            f"| gold calls 1 / 2 / 3+ ({g}) | "
            + " | ".join(
                f"{calls.get('1', 0)} / {calls.get('2', 0)} / {calls.get('3+', 0)}"
                if h == g
                else ""
                for h in GROUPS
            )
            + " |"
        )
    keys = sorted({k for g in GROUPS for k in S[g]["primary_by_gold_in_query"]})
    out += ["", "Value and omission errors split by whether the gold value appears verbatim "
            "(case-insensitive) in the query:", "",
            "| primary reason \\| gold value | all failures | regressions | both wrong |",
            "|---|---|---|---|"]  # fmt: skip
    for k in keys:
        out.append(
            f"| {k.replace('|', ' \\| ')} | "
            + " | ".join(str(S[g]["primary_by_gold_in_query"].get(k, 0)) for g in GROUPS)
            + " |"
        )
    out += ["", "Examples (first ids per class, chosen by the script, not by hand):", "",
            "| class | id (group) | query | difference |", "|---|---|---|---|"]  # fmt: skip
    for cls, exs in d["examples"].items():
        for e in exs[:2]:
            df = [x for x in e["diffs"] if x["reason"] == cls][:1]
            if df:
                diff = (f"`{df[0]['arg']}` gold {short(df[0].get('gold'), 35)}, "
                        f"pred {short(df[0].get('pred'), 35)}")  # fmt: skip
            else:
                diff = f"gold {short(e['gold'], 70)}<br>pred {short(e['pred'], 70)}"
            out.append(f"| {cls} | {e['id']} ({e['group']}) | {short(e['query'], 70)} | {diff} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
