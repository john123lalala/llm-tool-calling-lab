"""Create data_splits/splits.json. Refuses to overwrite an existing split (the test set is frozen).

Usage: python scripts/make_split.py [--seed 42] [--out data_splits/splits.json]
"""

import argparse
import json
import os
import sys

from llmlab.data import load_rows, make_split


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data_splits/splits.json")
    args = ap.parse_args()
    if os.path.exists(args.out):
        print(f"{args.out} exists; the split is frozen. Delete it by hand only if you mean it.")
        return 1
    rows = load_rows()
    split = make_split(list(rows), {i: r["query"] for i, r in rows.items()}, seed=args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(split, f)
    print(json.dumps(split["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
