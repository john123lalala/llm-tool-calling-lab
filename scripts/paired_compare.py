"""Paired comparison of two systems scored on the same examples.

Usage: python scripts/paired_compare.py results/A.json results/B.json --out results/compare_X.json
Reports B - A per metric with a paired bootstrap CI, and win/loss counts (examples where only
one of the two is correct).
"""

import argparse
import json

import numpy as np

from llmlab.metrics import METRICS
from llmlab.provenance import provenance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    A, B = json.load(open(args.a)), json.load(open(args.b))
    ea = {r["id"]: r for r in A["per_example"]}
    eb = {r["id"]: r for r in B["per_example"]}
    assert ea.keys() == eb.keys(), "systems were not scored on the same examples"
    ids = sorted(ea)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(ids), size=(args.n_boot, len(ids)))
    out = {}
    for m in METRICS:
        a = np.array([float(ea[i][m]) for i in ids])
        b = np.array([float(eb[i][m]) for i in ids])
        d = b - a
        boots = d[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out[m] = {
            "a_mean": float(a.mean()),
            "b_mean": float(b.mean()),
            "diff_b_minus_a": float(d.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "only_b_correct": int(((b == 1) & (a == 0)).sum()),
            "only_a_correct": int(((a == 1) & (b == 0)).sum()),
        }
    result = {
        "provenance": provenance(),
        "a": A["name"],
        "b": B["name"],
        "n": len(ids),
        "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "paired": True},
        "metrics": out,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    for m, r in out.items():
        print(
            f"{m:18s} {r['a_mean']:.3f} -> {r['b_mean']:.3f}  diff {r['diff_b_minus_a']:+.3f} "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  only_b {r['only_b_correct']} "
            f"only_a {r['only_a_correct']}"
        )


if __name__ == "__main__":
    main()
