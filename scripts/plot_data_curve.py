"""Plot the LoRA data-size curve and the within-run checkpoint curve on val. Static PNG.

Usage: python scripts/plot_data_curve.py --out docs/data_curve.png
All numbers are read from results/*.json.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
METRIC = "arg_exact"

BASE = "results/val_base_native.json"
SIZE_RUNS = [  # (val results, training summary)
    ("results/val_r16_n2000_e1_step125_native.json", "results/train/r16_n2000_e1/summary.json"),
    ("results/val_r16_n8000_e1_step500_native.json", "results/train/r16_n8000_e1/summary.json"),
    ("results/val_r16_full_e1_step3647_native.json", "results/train/r16_full_e1/summary.json"),
]
CKPTS = [f"results/val_r16_full_e1_step{s}_native.json" for s in (912, 1824, 2735, 3647)]


def metric(path: str) -> dict:
    return json.load(open(path))["metrics"]["all"][METRIC]


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def base_line(ax, b: dict) -> None:
    ax.axhline(b["mean"], color=TEXT2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(f"base model (0 examples): {b['mean']:.3f}", xy=(0.99, b["mean"]),
                xycoords=("axes fraction", "data"), ha="right", va="bottom",
                fontsize=9, color=TEXT2, xytext=(0, 3), textcoords="offset points")  # fmt: skip


def plot_series(ax, xs, ms, labels) -> None:
    lo = [m["mean"] - m["ci_low"] for m in ms]
    hi = [m["ci_high"] - m["mean"] for m in ms]
    ys = [m["mean"] for m in ms]
    ax.errorbar(
        xs, ys, yerr=[lo, hi], color=SERIES, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, capsize=0, elinewidth=1.2, zorder=3,
    )  # fmt: skip
    for x, y, lab in zip(xs, ys, labels, strict=True):
        ax.annotate(lab, xy=(x, y), xytext=(-7, 7), textcoords="offset points", ha="right",
                    va="bottom", fontsize=9, color=TEXT)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/data_curve.png")
    args = ap.parse_args()
    b = metric(BASE)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor("white")

    ns = [json.load(open(s))["n_train_used"] for _, s in SIZE_RUNS]
    steps = [json.load(open(s))["steps_total"] for _, s in SIZE_RUNS]
    ms = [metric(v) for v, _ in SIZE_RUNS]
    style(a1)
    base_line(a1, b)
    plot_series(a1, ns, ms, [f"{m['mean']:.3f}" for m in ms])
    a1.set_xscale("log")
    a1.set_xticks(ns)
    a1.set_xticklabels([f"{n:,}\n({s} steps)" for n, s in zip(ns, steps, strict=True)])
    a1.minorticks_off()
    a1.set_xlim(ns[0] / 1.8, ns[-1] * 1.8)
    a1.set_xlabel("training examples (1 epoch each; log scale)", color=TEXT2, fontsize=9)
    a1.set_ylabel(f"val {METRIC} (strict), n=499, 95% CI", color=TEXT2, fontsize=9)
    a1.set_title("Data-size curve: separate runs, full LR schedule each",
                 color=TEXT, fontsize=10, loc="left")  # fmt: skip

    cs = [metric(p) for p in CKPTS]
    xs = [912, 1824, 2735, 3647]
    style(a2)
    base_line(a2, b)
    plot_series(a2, xs, cs, [f"{m['mean']:.3f}" for m in cs])
    a2.set_xticks(xs)
    a2.set_xticklabels(["912\n(25%)", "1824\n(50%)", "2735\n(75%)", "3647\n(100%)"])
    a2.set_xlim(500, 4050)
    a2.set_xlabel("training step in the full run (58,339 examples, 1 epoch)", color=TEXT2,
                  fontsize=9)  # fmt: skip
    a2.set_title("Checkpoints of one run (LR not yet decayed before 100%)",
                 color=TEXT, fontsize=10, loc="left")  # fmt: skip

    lo = min([b["ci_low"]] + [m["ci_low"] for m in ms + cs]) - 0.02
    hi = max(m["ci_high"] for m in ms + cs) + 0.03
    for ax in (a1, a2):
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
