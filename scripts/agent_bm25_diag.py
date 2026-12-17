"""Descriptive BM25 diagnostic: where do the gold docs rank if the raw question is the query?

Usage: python scripts/agent_bm25_diag.py
Not used to tune the generator; it describes how much a single keyword search can solve.
"""

import json
from collections import defaultdict
from statistics import median

from llmlab.bm25 import BM25

corpus = [json.loads(x) for x in open("agent_world/corpus.jsonl")]
bm = BM25(corpus)
out = {}
for split in ("dev", "test"):
    tasks = [json.loads(x) for x in open(f"agent_world/tasks_{split}.jsonl")]
    rows = defaultdict(list)
    for t in tasks:
        if not t["gold_docs"]:
            top = bm.search(t["question"], k=1)
            rows[("no_answer", "-")].append({"top1_score": top[0][1] if top else 0.0})
            continue
        rank = {d: i + 1 for i, (d, _) in enumerate(bm.scores(t["question"]))}
        hops = [rank[d] for d in t["hop_order"]]
        rows[(t["qtype"], t["template"])].append({"ranks": hops})
    summ = {}
    for (q, tmpl), rs in sorted(rows.items()):
        if q == "no_answer":
            summ[f"{q}"] = {
                "n": len(rs),
                "top1_score_median": round(median(r["top1_score"] for r in rs), 2),
            }
            continue
        r1 = [r["ranks"][0] for r in rs]
        d = {"n": len(rs), "doc1_in_top5": sum(x <= 5 for x in r1), "doc1_rank_median": median(r1)}
        if len(rs[0]["ranks"]) > 1:
            r2 = [r["ranks"][1] for r in rs]
            d |= {"doc2_in_top5": sum(x <= 5 for x in r2), "doc2_rank_median": median(r2),
                  "both_in_top5": sum(max(r["ranks"]) <= 5 for r in rs)}  # fmt: skip
        summ[f"{q}/{tmpl}"] = d
    out[split] = summ
json.dump(out, open("results/agent/bm25_diag.json", "w"), indent=1)
for k, v in out["test"].items():
    print("test", k, v)
for q in ("single_hop", "multi_hop", "comparison"):
    agg = [v for k, v in out["test"].items() if k.startswith(q)]
    n = sum(v["n"] for v in agg)
    d1 = sum(v["doc1_in_top5"] for v in agg)
    both = sum(v.get("both_in_top5", v["doc1_in_top5"]) for v in agg)
    print(f"TOTAL test {q}: n={n} first gold doc in top5={d1} all gold docs in top5={both}")
