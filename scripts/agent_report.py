# ruff: noqa: E501
"""Experiment 4 test report: tables in Markdown plus results/agent/report_test.json.

Usage: python scripts/agent_report.py
Reads results/agent/<system>_test_<cond>[_rep].json and their trajectories.
"""

import json

import numpy as np

SYSTEMS = [
    ("closed", "Closed book (control)"),
    ("rule", "Rule-based (no LLM)"),
    ("single", "Single LLM call"),
    ("agent", "Agent-A (naive)"),
    ("agent_b", "Agent-B (revised)"),
]
QTYPES = ["single_hop", "multi_hop", "comparison", "no_answer"]


def load(name):
    try:
        res = json.load(open(f"results/agent/{name}.json"))
    except FileNotFoundError:
        return None, None
    rows = [json.loads(x) for x in open(res["trajectories"])]
    return res, {r["task_id"]: r for r in rows}


def fmt(ci):
    return f"{ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]" if ci["n"] else "-"


def paired(a, b, ids, n_boot=10_000, seed=0):
    d = np.array([float(a[i]["correct"]) - float(b[i]["correct"]) for i in ids])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": len(d),
        "only_a": int((d > 0).sum()),
        "only_b": int((d < 0).sum()),
    }


def main():
    out, md = {}, []
    runs = {}
    for s, _ in SYSTEMS:
        for cond in ("normal", "faults"):
            res, rows = load(f"{s}_test_{cond}")
            if res:
                runs[(s, cond)] = (res, rows)

    md.append("| system | condition | completion (all) | " + " | ".join(QTYPES) + " |")
    md.append("|---|---|---|" + "---|" * len(QTYPES))
    for s, label in SYSTEMS:
        for cond in ("normal", "faults"):
            if (s, cond) not in runs:
                continue
            m = runs[(s, cond)][0]["metrics"]["completion"]
            md.append(
                f"| {label} | {cond} | {fmt(m['all'])} | "
                + " | ".join(f"{m[q]['mean']:.3f} (n={m[q]['n']})" for q in QTYPES)
                + " |"
            )

    md.append("")
    md.append(
        "| system | condition | comparison: answer first | answer second | cite P | cite R | "
        "R, 1 gold doc | R, 2 gold docs | R, 3 gold docs | no_answer: empty citations |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for s, label in SYSTEMS:
        for cond in ("normal", "faults"):
            if (s, cond) not in runs:
                continue
            m = runs[(s, cond)][0]["metrics"]
            c = m["completion"]
            md.append(
                f"| {label} | {cond} | {c['comparison_first']['mean']:.3f} (n={c['comparison_first']['n']}) | "
                f"{c['comparison_second']['mean']:.3f} (n={c['comparison_second']['n']}) | "
                f"{m['citation_precision']['mean']:.3f} | {m['citation_recall']['mean']:.3f} | "
                + " | ".join(
                    f"{m[f'citation_recall_gold{k}']['mean']:.3f} (n={m[f'citation_recall_gold{k}']['n']})"
                    for k in (1, 2, 3)
                )
                + f" | {m['no_answer_empty_citations']['mean']:.3f} |"
            )

    md.append("")
    md.append(
        "| system | completion, normal | completion, faults | tasks with an injected failure | "
        "error recovery (completed among those) |"
    )
    md.append("|---|---|---|---|---|")
    for s, label in SYSTEMS:
        if (s, "faults") not in runs:
            continue
        mn = runs[(s, "normal")][0]["metrics"]
        mf = runs[(s, "faults")][0]["metrics"]
        md.append(
            f"| {label} | {mn['completion']['all']['mean']:.3f} | "
            f"{mf['completion']['all']['mean']:.3f} | {mf['tasks_with_injected_failure']} | "
            f"{fmt(mf['error_recovery'])} |"
        )

    md.append("")
    md.append(
        "| system | condition | mean model turns | mean tool calls | mean reads | mean prompt tokens | "
        "mean completion tokens | mean s/task (concurrency 8) | parse rate | no answer call | end reasons |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, label in SYSTEMS:
        for cond in ("normal", "faults"):
            if (s, cond) not in runs:
                continue
            m = runs[(s, cond)][0]["metrics"]
            pr = (
                f"{m['tool_call_parse_rate']:.3f}" if m["tool_call_parse_rate"] is not None else "-"
            )
            ends = ", ".join(f"{k}: {v}" for k, v in m["end_reasons"].items() if k)
            md.append(
                f"| {label} | {cond} | {m['mean_model_turns']:.2f} | {m['mean_tool_calls']:.2f} | "
                f"{m.get('mean_reads', 0):.2f} | {m['mean_prompt_tokens']:.0f} | "
                f"{m['mean_completion_tokens']:.0f} | {m['mean_seconds']:.2f} | {pr} | "
                f"{m['no_answer_call']} | {ends or '-'} |"
            )

    md.append("")
    md.append("Step distribution (model turns per task):")
    md.append("")
    for s in ("agent", "agent_b"):
        for cond in ("normal", "faults"):
            if (s, cond) in runs:
                md.append(f"- {s} {cond}: {runs[(s, cond)][0]['metrics']['step_distribution']}")

    md.append("")
    md.append(
        "| comparison (paired bootstrap, normal runs) | difference in completion [95% CI] | "
        "only first correct | only second correct |"
    )
    md.append("|---|---|---|---|")
    pairs = [
        ("agent_b", "single"),
        ("agent_b", "agent"),
        ("single", "agent"),
        ("single", "rule"),
        ("agent_b", "rule"),
    ]
    out["paired"] = {}
    for a, b in pairs:
        if (a, "normal") in runs and (b, "normal") in runs:
            ra, rb = runs[(a, "normal")][1], runs[(b, "normal")][1]
            for scope in ["all"] + QTYPES:
                ids = sorted(i for i in ra if scope == "all" or ra[i]["qtype"] == scope)
                p = paired(ra, rb, ids)
                out["paired"][f"{a}-{b}/{scope}"] = p
                if scope in ("all", "multi_hop"):
                    md.append(
                        f"| {a} - {b} ({scope}, n={p['n']}) | {p['diff']:+.3f} "
                        f"[{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | {p['only_a']} | {p['only_b']} |"
                    )

    md.append("")
    md.append(
        "| repeat of the normal run (non-determinism only) | completion, first run | "
        "completion, repeat | tasks whose correctness flipped |"
    )
    md.append("|---|---|---|---|")
    out["flips"] = {}
    for s, label in SYSTEMS:
        res, rows = load(f"{s}_test_normal_rep")
        if not res:
            continue
        first = runs[(s, "normal")][1]
        flips = sum(first[i]["correct"] != rows[i]["correct"] for i in first)
        out["flips"][s] = flips
        md.append(
            f"| {label} | {runs[(s, 'normal')][0]['metrics']['completion']['all']['mean']:.3f} | "
            f"{res['metrics']['completion']['all']['mean']:.3f} | {flips} / {len(first)} |"
        )

    json.dump(out, open("results/agent/report_test.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
