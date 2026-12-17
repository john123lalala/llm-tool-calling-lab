"""Print Markdown tables for RESULTS.md from results/<name>.json files.

Usage: python scripts/results_table.py results/test_*.json
       python scripts/results_table.py --compact results/val_*.json   (one overall table)
"""

import json
import sys

METRICS = ("json_valid", "tool_selection", "arg_exact", "arg_exact_lenient")
GROUPS = ("all", "calls_1", "calls_2", "calls_3+")


def cell(m: dict) -> str:
    return f"{m['mean']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def table(results: list[dict], key: str, metrics: tuple[str, ...]) -> list[str]:
    lines = []
    for g in GROUPS:
        n = None
        rows = []
        for r in results:
            block = r[key]["metrics"] if key == "posthoc_diagnostic" else r["metrics"]
            if block is None:
                continue
            n = block[g][metrics[0]]["n"]
            rows.append(f"| {r['name']} | " + " | ".join(cell(block[g][m]) for m in metrics) + " |")
        if not rows:
            continue
        lines += [f"**{g}** (n={n})", "", "| system | " + " | ".join(metrics) + " |",
                  "|---" * (len(metrics) + 1) + "|", *rows, ""]  # fmt: skip
    return lines


def compact(results: list[dict]) -> list[str]:
    head = "| system | " + " | ".join(METRICS) + " | arg_exact 1 / 2 / 3+ calls |"
    lines = [head, "|---" * (len(METRICS) + 2) + "|"]
    for r in results:
        g = r["metrics"]
        by_calls = " / ".join(f"{g[k]['arg_exact']['mean']:.3f}" for k in GROUPS[1:])
        lines.append(
            f"| {r['name']} | "
            + " | ".join(cell(g["all"][m]) for m in METRICS)
            + f" | {by_calls} |"
        )
    return lines


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--compact":
        print("\n".join(compact([json.load(open(p)) for p in args[1:]])))
        return
    results = [json.load(open(p)) for p in args]
    out = ["### Main metrics (pre-registered)", "", *table(results, "metrics", METRICS)]
    ph = [r for r in results if r.get("posthoc_diagnostic")]
    if ph:
        out += ["### Post-hoc diagnostic: NOT a pre-registered metric, not in the main table", "",
                ph[0]["posthoc_diagnostic"]["note"], "",
                "| system | outputs repaired |", "|---|---|",
                *[f"| {r['name']} | {r['posthoc_diagnostic']['n_repaired']} |" for r in ph], "",
                *table(ph, "posthoc_diagnostic", METRICS)]  # fmt: skip
    out += ["### Run info", "", "| system | truncated | peak VRAM (GB) | wall (s) | commit |",
            "|---|---|---|---|---|"]  # fmt: skip
    for r in results:
        rt = r["runtime"]
        out.append(
            f"| {r['name']} | {r['truncated']} | {rt['peak_vram_gb']:.2f} | "
            f"{rt['wall_seconds_this_run']:.0f} | {r['provenance']['git_commit'][:7]} |"
        )
    print("\n".join(out))


if __name__ == "__main__":
    main()
