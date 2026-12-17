"""Closed-loop streaming load generator for an OpenAI-compatible server (vLLM).

Usage:
  python scripts/bench_serving.py --model-name Qwen/Qwen2.5-0.5B-Instruct --name vllm_base \
      --startup ~/llm-lab-artifacts/vllm/base_startup.json

Prompts: native_prompt() of the first --n-prompts test examples (prompts only, never scored).
Every request asks for exactly --max-tokens output tokens (ignore_eos), so TPOT and throughput
compare across systems. Each concurrency level starts with a warmup that is not measured.

--natural-stop: no ignore_eos, the model stops at <|im_end|> (max_tokens defaults to 384), which is
closer to a real tool-calling load; output lengths then differ per request and are reported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import httpx
from transformers import AutoTokenizer

from llmlab.bench import GpuMemSampler, summarize_requests
from llmlab.data import load_rows, load_splits
from llmlab.prompts import native_prompt
from llmlab.provenance import provenance


async def one_request(client, body: dict) -> dict:
    t0 = time.perf_counter()
    ttft, n_chunks, n_usage = None, 0, None
    async with client.stream("POST", "/v1/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                n_usage = d["usage"]["completion_tokens"]
            if d.get("choices") and d["choices"][0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_chunks += 1
    e2e = time.perf_counter() - t0
    return {"ttft_s": ttft if ttft is not None else e2e, "e2e_s": e2e,
            "n_out": n_usage if n_usage is not None else n_chunks}  # fmt: skip


async def run_level(base_url, model, prompts, conc, n_req, n_warm, max_tokens, natural) -> tuple:
    body = lambda k: {  # noqa: E731
        "model": model, "prompt": prompts[k % len(prompts)], "max_tokens": max_tokens,
        "ignore_eos": not natural, "temperature": 0.0, "top_p": 1.0, "top_k": -1,
        "repetition_penalty": 1.0, "stream": True, "stream_options": {"include_usage": True},
    }  # fmt: skip
    limits = httpx.Limits(max_connections=conc + 4, max_keepalive_connections=conc + 4)
    async with httpx.AsyncClient(base_url=base_url, timeout=600, limits=limits) as client:

        async def closed_loop(n: int, record: list | None):
            counter = iter(range(n))

            async def worker():
                for k in counter:
                    res = await one_request(client, body(k))
                    if record is not None:
                        record.append(res)

            await asyncio.gather(*(worker() for _ in range(conc)))

        await closed_loop(n_warm, None)
        reqs: list = []
        with GpuMemSampler() as mem:
            t0 = time.perf_counter()
            await closed_loop(n_req, reqs)
            wall = time.perf_counter() - t0
    return reqs, wall, mem.peak_mb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=None, help="128, or 384 with --natural-stop")
    ap.add_argument("--natural-stop", action="store_true")
    ap.add_argument("--startup", default=None, help="startup json from vllm_server.py")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 384 if args.natural_stop else 128

    rows, splits = load_rows(), load_splits()
    ids = splits["test"][: args.n_prompts]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = [native_prompt(tok, rows[i]) for i in ids]
    plen = sorted(len(tok(p)["input_ids"]) for p in prompts)
    levels = {}
    for c in args.concurrency:
        n_req, n_warm = max(200, 10 * c), max(8, 2 * c)
        reqs, wall, peak = asyncio.run(
            run_level(
                args.base_url,
                args.model_name,
                prompts,
                c,
                n_req,
                n_warm,
                args.max_tokens,
                args.natural_stop,
            )
        )
        s = summarize_requests(reqs, wall)
        s.update(
            {
                "concurrency": c,
                "warmup_requests": n_warm,
                "gpu_mem_used_mb_peak": peak,
                "all_requests_full_length": all(r["n_out"] == args.max_tokens for r in reqs),
            }
        )
        lens = sorted(r["n_out"] for r in reqs)
        s["output_len"] = {"min": lens[0], "p50": lens[len(lens) // 2],
                           "p95": lens[int(0.95 * (len(lens) - 1))], "max": lens[-1],
                           "mean": sum(lens) / len(lens),
                           "hit_max_tokens": sum(n >= args.max_tokens for n in lens)}  # fmt: skip
        levels[str(c)] = s
        print(
            f"  c={c:>2} n={n_req} ttft p50/p95 {s['ttft_p50_ms']:.0f}/{s['ttft_p95_ms']:.0f} ms "
            f"tpot {s['tpot_mean_ms']:.2f} ms e2e p95 {s['e2e_p95_ms']:.0f} ms "
            f"{s['output_tokens_per_s']:.0f} tok/s {s['requests_per_s']:.2f} req/s "
            f"mem {peak} MB",
            flush=True,
        )
    result = {
        "name": args.name,
        "provenance": provenance(),
        "config": {
            "engine": "vllm",
            "model_name": args.model_name,
            "endpoint": "/v1/completions",
            "stream": True,
            "max_tokens": args.max_tokens,
            "ignore_eos": True,
            "prompt_source": f"native_prompt() of test[:{args.n_prompts}] (not scored)",
            "prompt_ids": ids,
            "prompt_tokens": {"min": plen[0], "p50": plen[len(plen) // 2], "max": plen[-1]},
            "requests_per_level": "max(200, 10*c), plus max(8, 2*c) warmup not measured",
            "closed_loop": True,
        },  # fmt: skip
        "startup": json.load(open(os.path.expanduser(args.startup))) if args.startup else None,
        "levels": levels,
    }
    with open(os.path.join(args.out_dir, f"bench_{args.name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
