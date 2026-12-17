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
            d |= {
                "doc2_in_top5": sum(x <= 5 for x in r2),
                "doc2_rank_median": median(r2),
                "both_in_top5": sum(max(r["ranks"]) <= 5 for r in rs),
            }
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

# ---------------------------------------------------------------- snippet diagnostic
# search() will return each hit's title plus the first SNIPPET_CHARS characters of its text.
# How often is the needed fact visible in that snippet, without read()? Descriptive only.
from llmlab.agent_eval import contains, norm_tokens  # noqa: E402
from llmlab.world import World  # noqa: E402

SNIPPET_CHARS = 200
w = World()
docs = {d.doc_id: d for d in w.docs}


def in_snip(did: str, aliases: list[str]) -> bool:
    s = norm_tokens(docs[did].text[:SNIPPET_CHARS])
    return any(contains(s, norm_tokens(a)) for a in aliases)


by_fact = defaultdict(lambda: [0, 0])
for d in w.docs:
    for typ, _, al in d.facts:
        by_fact[f"{d.kind}/{typ}"][0] += 1
        by_fact[f"{d.kind}/{typ}"][1] += in_snip(d.doc_id, al)
COMP_ATTR = {
    "founded_earlier": ("C", "founded"),
    "more_employees": ("C", "employees"),
    "launched_earlier": ("R", "launched"),
    "cheaper": ("R", "price"),
}
snip = {
    "snippet_chars": SNIPPET_CHARS,
    "facts_by_doc_kind": {k: {"n": n, "in_snippet": h} for k, (n, h) in sorted(by_fact.items())},
}
for split in ("dev", "test"):
    agg = defaultdict(lambda: [0, 0])
    for t in (json.loads(x) for x in open(f"agent_world/tasks_{split}.jsonl")):
        if t["qtype"] == "no_answer":
            continue
        if t["qtype"] == "comparison":
            ok = True
            for eid in t["entity"].split(">"):
                if t["template"] == "more_remote":
                    did, val = w.doc_of[(eid, "policy")], str(w.policy_of[eid]["days"])
                else:
                    kind, attr = COMP_ATTR[t["template"]]
                    ent = (w.C if kind == "C" else w.R)[eid]
                    did = w.doc_of[(eid, "profile" if kind == "C" else "product")]
                    val = str(ent[attr])
                ok &= in_snip(did, [val])
        else:  # the gold doc that states the answer
            holders = [
                d
                for d in t["gold_docs"]
                if contains(norm_tokens(docs[d].text), norm_tokens(t["answer"]))
            ]
            ok = any(in_snip(d, t["answer_aliases"]) for d in holders)
        agg[t["qtype"]][0] += 1
        agg[t["qtype"]][1] += ok
    snip[split] = {q: {"n": n, "answer_fact_in_snippet": h} for q, (n, h) in sorted(agg.items())}
out["snippet"] = snip
json.dump(out, open("results/agent/bm25_diag.json", "w"), indent=1)
for k, v in snip["facts_by_doc_kind"].items():
    print(f"fact {k}: {v['in_snippet']}/{v['n']} in snippet")
for q, v in snip["test"].items():
    print(f"test {q}: answer fact in snippet {v['answer_fact_in_snippet']}/{v['n']}")
