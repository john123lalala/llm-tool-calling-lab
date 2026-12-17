"""Correctness check of a running vLLM server on the eval set (same prompts and metrics as HF).

Usage:
  python scripts/eval_vllm.py --split val --model-name Qwen/Qwen2.5-0.5B-Instruct \
      --name vllm_val_base --compare results/val_base_native.json
  python scripts/eval_vllm.py --split val --model-name toolcall --name vllm_val_lora \
      --compare results/val_r16_full_e1_step3647_native.json

Sends the exact native_prompt() string to /v1/completions with greedy settings, scores with
llmlab.metrics, and (with --compare) reports how many outputs are byte-identical to HF's.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import httpx
from transformers import AutoTokenizer

from llmlab.data import load_rows, load_splits
from llmlab.metrics import aggregate, parse_output, score_example
from llmlab.prompts import native_prompt
from llmlab.provenance import provenance

GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "seed": 0}


async def run(prompts: dict, args) -> dict:
    sem = asyncio.Semaphore(args.concurrency)
    out = {}
    async with httpx.AsyncClient(base_url=args.base_url, timeout=600) as client:

        async def one(i):
            async with sem:
                body = {"model": args.model_name, "prompt": prompts[i],
                        "max_tokens": args.max_new_tokens, **GREEDY}  # fmt: skip
                r = await client.post("/v1/completions", json=body)
                r.raise_for_status()
                c = r.json()["choices"][0]
                out[i] = {"output": c["text"], "finish_reason": c["finish_reason"]}

        await asyncio.gather(*(one(i) for i in prompts))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--name", required=True)
    ap.add_argument("--compare", default=None, help="HF results json for output identity")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    rows, splits = load_rows(), load_splits()
    ids = splits[args.split]
    if args.split == "test" and os.path.exists(os.path.join(args.out_dir, f"{args.name}.json")):
        sys.exit(f"{args.name}.json exists: test is evaluated once per model")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = {i: native_prompt(tok, rows[i]) for i in ids}
    outs = asyncio.run(run(prompts, args))

    os.makedirs(os.path.join(args.out_dir, "preds"), exist_ok=True)
    with open(os.path.join(args.out_dir, "preds", f"{args.name}.jsonl"), "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, **outs[i]}, ensure_ascii=False) + "\n")
    scored = []
    for i in ids:
        s = score_example(parse_output(outs[i]["output"], "tool_call"), rows[i]["answers"],
                          rows[i]["tools"])  # fmt: skip
        scored.append({**s, "id": i, "n_gold_calls": len(rows[i]["answers"])})
    identity = None
    if args.compare:
        ref = json.load(open(args.compare))
        ref_preds = args.compare.replace("results/", "results/preds/").replace(".json", ".jsonl")
        hf = {json.loads(line)["id"]: json.loads(line)["output"] for line in open(ref_preds)}
        same = sum(outs[i]["output"].strip() == hf[i].strip() for i in ids)
        ref_by_id = {r["id"]: r for r in ref["per_example"]}
        agree = sum(s["arg_exact"] == ref_by_id[s["id"]]["arg_exact"] for s in scored)
        identity = {"reference": ref["name"], "byte_identical_outputs": same, "n": len(ids),
                    "arg_exact_agreement": agree}  # fmt: skip
    result = {
        "name": args.name,
        "provenance": provenance(),
        "config": {
            "engine": "vllm",
            "endpoint": "/v1/completions",
            "model_name": args.model_name,
            "split": args.split,
            "n_examples": len(ids),
            "prompt": "native_prompt()",
            "sampling": {**GREEDY, "max_tokens": args.max_new_tokens},
            "concurrency": args.concurrency,
            "base_url": args.base_url,
        },  # fmt: skip
        "metrics": aggregate(scored),
        "truncated": sum(outs[i]["finish_reason"] == "length" for i in ids),
        "identity_vs_hf": identity,
        "per_example": scored,
    }
    with open(os.path.join(args.out_dir, f"{args.name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    a = result["metrics"]["all"]
    print(f"{args.name}: " + " ".join(f"{m}={a[m]['mean']:.3f}" for m in a)
          + f" truncated={result['truncated']} identity={identity}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
