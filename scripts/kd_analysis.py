"""Experiment 5 test analysis: one table, paired comparisons, error inheritance.

Usage: python scripts/kd_analysis.py --kd-name test_kd3b_<variant>_n8000_e1_step<N>_native
Reads results/<name>.json and results/preds/<name>.jsonl; writes results/kd_analysis_test.json.
"""

import argparse
import json
from collections import Counter

import numpy as np

from llmlab.data import load_rows
from llmlab.metrics import canonical_call, is_valid_shape, parse_output, score_example

BASE = "test_Qwen2.5-0.5B-Instruct_native"
GOLD_FULL = "test_r16_full_e1_step3647_native"
GOLD_8K = "test_r16_n8000_e1_step500_native"
TEACHER = "teacher3b_test_native"


def load(name, rows):
    preds = {}
    for line in open(f"results/preds/{name}.jsonl"):
        r = json.loads(line)
        parsed = parse_output(r["output"], "tool_call")
        row = rows[r["id"]]
        ok = score_example(parsed, row["answers"], row["tools"])["arg_exact"]
        calls = Counter(canonical_call(c) for c in parsed) if is_valid_shape(parsed) else None
        preds[r["id"]] = {"correct": bool(ok), "calls": calls, "raw": r["output"]}
    return preds


def paired(a, b, ids, n_boot=10_000, seed=0):
    d = np.array([float(a[i]["correct"]) - float(b[i]["correct"]) for i in ids])
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "only_first": int((d > 0).sum()),
        "only_second": int((d < 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kd-name", required=True)
    args = ap.parse_args()
    rows = load_rows()
    names = {
        "base (no fine-tuning)": BASE,
        "gold-8k student": GOLD_8K,
        "distilled student (teacher labels, 8k)": args.kd_name,
        "gold-full student (58k)": GOLD_FULL,
        "teacher Qwen2.5-3B": TEACHER,
    }
    P = {k: load(v, rows) for k, v in names.items()}
    ids = sorted(P["teacher Qwen2.5-3B"])
    assert all(sorted(p) == ids for p in P.values())
    out = {"n": len(ids), "files": names, "arg_exact_strict": {}, "paired": {}}
    md = [
        "| model | test arg_exact (strict), recomputed from preds | result file |",
        "|---|---|---|",
    ]
    for k, p in P.items():
        acc = sum(p[i]["correct"] for i in ids) / len(ids)
        out["arg_exact_strict"][k] = acc
        md.append(f"| {k} | {acc:.3f} | `results/{names[k]}.json` |")
    kd, g8, te, gf, base = (
        P["distilled student (teacher labels, 8k)"],
        P["gold-8k student"],
        P["teacher Qwen2.5-3B"],
        P["gold-full student (58k)"],
        P["base (no fine-tuning)"],
    )
    md += [
        "",
        "| paired comparison (test, n=1000) | difference [95% CI] | only first correct | "
        "only second correct |",
        "|---|---|---|---|",
    ]
    for label, a, b in (
        ("distilled - gold-8k", kd, g8),
        ("distilled - base", kd, base),
        ("teacher - gold-full", te, gf),
        ("distilled - teacher", kd, te),
    ):
        p = paired(a, b, ids)
        out["paired"][label] = p
        md.append(
            f"| {label} | {p['diff']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | "
            f"{p['only_first']} | {p['only_second']} |"
        )

    t_wrong = [i for i in ids if not te[i]["correct"]]
    kd_wrong = [i for i in ids if not kd[i]["correct"]]
    g8_wrong = [i for i in ids if not g8[i]["correct"]]
    both = [i for i in t_wrong if not kd[i]["correct"]]
    copy = [i for i in both if kd[i]["calls"] is not None and kd[i]["calls"] == te[i]["calls"]]
    both_g8 = [i for i in t_wrong if not g8[i]["correct"]]
    copy_g8 = [
        i for i in both_g8 if g8[i]["calls"] is not None and g8[i]["calls"] == te[i]["calls"]
    ]
    inh = {
        "teacher_wrong": len(t_wrong),
        "distilled_wrong": len(kd_wrong),
        "gold8k_wrong": len(g8_wrong),
        "share_of_teacher_errors_also_wrong_distilled": len(both) / len(t_wrong),
        "share_of_teacher_errors_also_wrong_gold8k": len(both_g8) / len(t_wrong),
        "share_of_distilled_errors_where_teacher_wrong": len(both) / len(kd_wrong),
        "share_of_gold8k_errors_where_teacher_wrong": len(both_g8) / len(g8_wrong),
        "identical_wrong_calls_distilled_vs_teacher": f"{len(copy)}/{len(both)}",
        "identical_wrong_calls_gold8k_vs_teacher": f"{len(copy_g8)}/{len(both_g8)}",
        "distilled_correct_where_teacher_wrong": len(t_wrong) - len(both),
        "gold8k_correct_where_teacher_wrong": len(t_wrong) - len(both_g8),
    }
    out["inheritance"] = inh
    md += [
        "",
        "| error inheritance (test) | distilled student | gold-8k student (reference) |",
        "|---|---|---|",
        f"| wrong tasks | {len(kd_wrong)} | {len(g8_wrong)} |",
        f"| of the teacher's {len(t_wrong)} wrong tasks, also wrong | {len(both)} "
        f"({len(both) / len(t_wrong):.1%}) | {len(both_g8)} ({len(both_g8) / len(t_wrong):.1%}) |",
        f"| of the student's wrong tasks, teacher also wrong | "
        f"{len(both) / len(kd_wrong):.1%} | {len(both_g8) / len(g8_wrong):.1%} |",
        f"| both wrong with identical calls to the teacher | {len(copy)}/{len(both)} | "
        f"{len(copy_g8)}/{len(both_g8)} |",
    ]
    json.dump(out, open("results/kd_analysis_test.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
