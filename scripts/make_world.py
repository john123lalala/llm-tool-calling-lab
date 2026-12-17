"""Generate the Experiment 4 corpus and tasks from the seeded fact table.

Usage: python scripts/make_world.py [--force]
Writes agent_world/{world.json, corpus.jsonl, tasks_dev.jsonl, tasks_test.jsonl}.
Refuses to overwrite existing task files unless --force (tasks are frozen once committed).
"""

import argparse
import json
import os
import sys

from llmlab.world import TASK_SEED, WORLD_SEED, World, make_tasks

OUT = "agent_world"


def dump(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(f"{OUT}/tasks_test.jsonl") and not args.force:
        sys.exit(
            "agent_world/tasks_test.jsonl exists; tasks are frozen (--force only before freezing)"
        )
    os.makedirs(OUT, exist_ok=True)
    w = World()
    dev, test = make_tasks(w)
    table = {"world_seed": WORLD_SEED, "task_seed": TASK_SEED, "cities": w.cities,
             "companies": w.companies, "people": w.people, "products": w.products,
             "policies": w.policies}  # fmt: skip
    with open(f"{OUT}/world.json", "w") as f:
        json.dump(table, f, indent=1)
    dump(f"{OUT}/corpus.jsonl", [{"doc_id": d.doc_id, "title": d.title, "text": d.text,
                                  "kind": d.kind} for d in w.docs])  # fmt: skip
    dump(f"{OUT}/tasks_dev.jsonl", dev)
    dump(f"{OUT}/tasks_test.jsonl", test)
    words = [len(d.text.split()) for d in w.docs]
    print(
        f"docs={len(w.docs)} words min/mean/max="
        f"{min(words)}/{sum(words) / len(words):.0f}/{max(words)}"
        f" dev={len(dev)} test={len(test)}"
    )


if __name__ == "__main__":
    main()
