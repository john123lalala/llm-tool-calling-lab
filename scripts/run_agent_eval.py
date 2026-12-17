"""Run one Experiment 4 system on dev or test and score it.

Usage (in ~/venvs/vllm, with the 3B vLLM server running for LLM systems):
  python scripts/run_agent_eval.py --system agent --split dev --faults 0.0 --tag r1
Systems: rule, single, agent, closed. Writes results/agent/<system>_<split>_<cond>[_<tag>].json
and the trajectories to results/agent/traj/<same name>.jsonl. Test runs refuse to overwrite.
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter

import httpx

from llmlab import agent_systems as S
from llmlab.agent_eval import answer_correct, citation_pr
from llmlab.bm25 import BM25, K1, B
from llmlab.metrics import bootstrap_ci
from llmlab.provenance import provenance

PROMPTS = {
    "agent": S.AGENT_PROMPT,
    "agent_b": S.AGENT_B_PROMPT,
    "single": S.SINGLE_PROMPT,
    "closed": S.CLOSED_PROMPT,
}


def summarize(rows: list[dict], system: str) -> dict:
    def ci(xs):
        return bootstrap_ci([float(x) for x in xs])

    out = {"completion": {"all": ci(r["correct"] for r in rows)}}
    for q in ("single_hop", "multi_hop", "comparison", "no_answer"):
        out["completion"][q] = ci(r["correct"] for r in rows if r["qtype"] == q)
    for pos in ("first", "second"):
        out["completion"][f"comparison_{pos}"] = ci(
            r["correct"] for r in rows if r.get("answer_position") == pos
        )
    ans = [r for r in rows if r["qtype"] != "no_answer"]
    out["citation_precision"] = ci(r["precision"] for r in ans)
    out["citation_recall"] = ci(r["recall"] for r in ans)
    for k in (1, 2, 3):
        out[f"citation_recall_gold{k}"] = ci(r["recall"] for r in ans if r["n_gold"] == k)
    na = [r for r in rows if r["qtype"] == "no_answer"]
    out["no_answer_empty_citations"] = ci(not r["citations"] for r in na)
    hit = [r for r in rows if r["injected_failures"] > 0]
    out["error_recovery"] = ci(r["correct"] for r in hit)
    out["tasks_with_injected_failure"] = len(hit)
    out["no_answer_call"] = sum(r["answer"] is None for r in rows)
    turns = sum(r["model_turns"] for r in rows)
    out["tool_call_parse_rate"] = (
        sum(r.get("turns_with_tool_call", 0) for r in rows) / turns if turns else None
    )
    out["guard_blocks"] = sum(r.get("guard_blocks", 0) for r in rows)
    out["mean_reads"] = sum(c["tool"] == "read" for r in rows for c in r["env_calls"]) / len(rows)
    out["parse_errors"] = sum(len(r.get("parse_errors", [])) for r in rows)
    out["step_distribution"] = dict(sorted(Counter(r["model_turns"] for r in rows).items()))
    out["end_reasons"] = dict(Counter(r.get("end") for r in rows))
    for k in ("model_turns", "tool_calls", "prompt_tokens", "completion_tokens", "seconds"):
        out[f"mean_{k}"] = sum(r[k] for r in rows) / len(rows)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--system", required=True, choices=["rule", "single", "agent", "agent_b", "closed"]
    )
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--faults", type=float, default=0.0)
    ap.add_argument("--fault-seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--min-score", type=float, default=0.0, help="rule system NOT FOUND threshold")
    args = ap.parse_args()
    cond = "faults" if args.faults > 0 else "normal"
    name = f"{args.system}_{args.split}_{cond}" + (f"_{args.tag}" if args.tag else "")
    out_path, traj_path = f"results/agent/{name}.json", f"results/agent/traj/{name}.jsonl"
    if args.split == "test" and os.path.exists(out_path):
        sys.exit(f"{out_path} exists: test runs once per system and condition")
    os.makedirs("results/agent/traj", exist_ok=True)
    corpus = [json.loads(x) for x in open("agent_world/corpus.jsonl")]
    tasks = [json.loads(x) for x in open(f"agent_world/tasks_{args.split}.jsonl")]
    bm25 = BM25(corpus)
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client:

        async def one(task):
            async with sem:
                env = S.Env(
                    corpus, bm25, args.system, task["task_id"], args.faults, args.fault_seed
                )
                chat = S.Chat(client, args.url, args.model) if args.system != "rule" else None
                res, info, secs = await S.run_task(args.system, task, env, chat, args.min_score)
            answer = res["answer"] if res else None
            cites = res["citations"] if res else []
            p, r = citation_pr(cites, task["gold_docs"])
            row = {
                "task_id": task["task_id"],
                "qtype": task["qtype"],
                "template": task["template"],
                "answer_position": task.get("answer_position"),
                "question": task["question"],
                "gold": task["answer"],
                "gold_docs": task["gold_docs"],
                "n_gold": len(task["gold_docs"]),
                "answer": answer,
                "citations": cites,
                "correct": answer is not None and answer_correct(answer, task),
                "precision": p,
                "recall": r,
                "injected_failures": env.n_injected,
                "tool_calls": len(env.calls),
                "seconds": secs,
                "prompt_tokens": chat.prompt_tokens if chat else 0,
                "completion_tokens": chat.completion_tokens if chat else 0,
                **info,
                "env_calls": env.calls,
                "turns": chat.turns if chat else [],
            }
            print(
                f"{task['task_id']} {'OK ' if row['correct'] else 'BAD'} turns={row['model_turns']}"
                f" {str(answer)[:40]!r}",
                flush=True,
            )
            return row

        rows = await asyncio.gather(*(one(t) for t in tasks))

    rows.sort(key=lambda r: r["task_id"])
    with open(traj_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = summarize(rows, args.system)
    result = {
        "provenance": provenance(),
        "system": args.system,
        "split": args.split,
        "condition": cond,
        "config": {
            **vars(args),
            "bm25_k1": K1,
            "bm25_b": B,
            "max_steps": S.MAX_STEPS,
            "retries": S.RETRIES,
            "snippet_chars": S.SNIPPET_CHARS,
            "system_prompt": PROMPTS.get(args.system),
        },
        "metrics": summ,
        "trajectories": traj_path,
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    c = summ["completion"]
    print(
        f"{name}: completion={c['all']['mean']:.3f} "
        + " ".join(
            f"{q}={c[q]['mean']:.2f}"
            for q in ("single_hop", "multi_hop", "comparison", "no_answer")
        )
        + f" cite_P={summ['citation_precision']['mean']:.2f}"
        f" cite_R={summ['citation_recall']['mean']:.2f}"
        f" parse={summ['tool_call_parse_rate']} no_answer_call={summ['no_answer_call']}"
        f" steps={summ['step_distribution']} end={summ['end_reasons']}"
        f" recovery={summ['error_recovery']['mean']:.2f} (n={summ['tasks_with_injected_failure']})"
    )


if __name__ == "__main__":
    asyncio.run(main())
