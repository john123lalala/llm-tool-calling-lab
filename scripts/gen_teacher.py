"""Sequence-level distillation data: the teacher answers the training prompts of a gold run.

Usage (vLLM server with the teacher running, in ~/venvs/vllm):
  python scripts/gen_teacher.py --run-summary ~/llm-lab-artifacts/runs/r16_n8000_e1/summary.json \
      --out ~/llm-lab-artifacts/teacher/qwen3b_r16_n8000.jsonl
The ids are recomputed exactly as train_lora.py chose them and checked against the run's
train_ids_sha256. Same prompt (native_prompt with the student tokenizer; the 3B and 0.5B chat
templates are identical) and greedy settings as eval_vllm.py. `parsable` uses only the output
(parse_output "tool_call" + shape check), never gold.
Writes stats to results/teacher_labels_<name>.json.
"""

import argparse
import asyncio
import hashlib
import json
import os
import random

import httpx
from transformers import AutoTokenizer

from llmlab.data import load_rows, load_splits
from llmlab.metrics import is_valid_shape, parse_output, score_example
from llmlab.prompts import native_prompt
from llmlab.provenance import provenance

GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "seed": 0}


async def generate(prompts, model, url, max_tokens, conc):
    sem = asyncio.Semaphore(conc)
    out = {}
    async with httpx.AsyncClient(base_url=url, timeout=600) as client:

        async def one(i, p):
            async with sem:
                body = {"model": model, "prompt": p, "max_tokens": max_tokens, **GREEDY}
                r = await client.post("/v1/completions", json=body)
                r.raise_for_status()
                c = r.json()["choices"][0]
                out[i] = (c["text"], c["finish_reason"])
                if len(out) % 1000 == 0:
                    print(f"{len(out)}/{len(prompts)}", flush=True)

        await asyncio.gather(*(one(i, p) for i, p in prompts.items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    summ = json.load(open(os.path.expanduser(args.run_summary)))
    cfg = summ["config"]
    ids = list(load_splits()["train"])
    random.Random(cfg["seed"]).shuffle(ids)
    ids = ids[: cfg["n_train"]]
    ids = [i for i in ids if i not in set(summ["dropped_ids"])]
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert sha == summ["train_ids_sha256"], "recomputed ids differ from the gold run"
    rows = load_rows()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = {i: native_prompt(tok, rows[i]) for i in ids}
    gen = asyncio.run(
        generate(prompts, args.model, args.url, args.max_new_tokens, args.concurrency)
    )
    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)
    n_pars = n_trunc = n_correct = 0
    with open(os.path.expanduser(args.out), "w") as f:
        for i in ids:
            text, fin = gen[i]
            parsed = parse_output(text, "tool_call")
            ok = is_valid_shape(parsed)
            # reported only, never used for filtering
            correct = score_example(parsed, rows[i]["answers"], rows[i]["tools"])["arg_exact"]
            n_pars += ok
            n_trunc += fin == "length"
            n_correct += bool(correct)
            f.write(
                json.dumps({"id": i, "text": text, "finish_reason": fin, "parsable": ok}) + "\n"
            )
    name = os.path.splitext(os.path.basename(args.out))[0]
    stats = {"provenance": provenance(), "config": vars(args), "n": len(ids),
             "train_ids_sha256": sha, "parsable": n_pars, "truncated": n_trunc,
             "arg_exact_vs_gold_report_only": n_correct, "labels_file": args.out}  # fmt: skip
    json.dump(stats, open(f"results/teacher_labels_{name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("provenance", "config")}))


if __name__ == "__main__":
    main()
