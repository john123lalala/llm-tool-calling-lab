"""HF Transformers generate() speed baseline on the same prompts as bench_serving.py.

Usage:
  python scripts/bench_hf.py --name hf_base
  python scripts/bench_hf.py --name hf_lora \
      --adapter ~/llm-lab-artifacts/runs/r16_full_e1/ckpt_step_3647

Static batching: "concurrency" c means batches of c prompts (left padded) generated together;
requests in a batch all start when the batch starts. Every request produces exactly
--max-tokens tokens (min_new_tokens = max_new_tokens), greedy. TTFT is the time until the first
new token of the batch exists (prefill + one step). One warmup batch per level is not measured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

from llmlab.bench import GpuMemSampler, summarize_requests
from llmlab.data import load_rows, load_splits
from llmlab.prompts import native_prompt
from llmlab.provenance import provenance


class FirstTokenTimer(StoppingCriteria):
    def __init__(self):
        self.t_first = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.t_first is None:
            torch.cuda.synchronize()
            self.t_first = time.perf_counter()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    rows, splits = load_rows(), load_splits()
    ids = splits["test"][: args.n_prompts]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    prompts = [native_prompt(tok, rows[i]) for i in ids]
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).cuda()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, os.path.expanduser(args.adapter))
    model.eval()
    load_s = time.perf_counter() - t_load
    gen = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
               repetition_penalty=1.0, max_new_tokens=args.max_tokens,
               min_new_tokens=args.max_tokens, pad_token_id=tok.pad_token_id)  # fmt: skip

    def run_batch(batch_prompts):
        enc = tok(batch_prompts, return_tensors="pt", padding=True).to("cuda")
        timer = FirstTokenTimer()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, **gen, stopping_criteria=[timer])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        n_new = out.shape[1] - enc["input_ids"].shape[1]
        return [{"ttft_s": timer.t_first - t0, "e2e_s": t1 - t0, "n_out": n_new}] * len(
            batch_prompts
        )

    levels = {}
    for c in args.concurrency:
        n_req = max(64, 4 * c)
        run_batch([prompts[k % len(prompts)] for k in range(c)])  # warmup, not measured
        torch.cuda.reset_peak_memory_stats()
        reqs = []
        with GpuMemSampler() as mem:
            t0 = time.perf_counter()
            for b in range(0, n_req, c):
                reqs += run_batch([prompts[k % len(prompts)] for k in range(b, b + c)])
            wall = time.perf_counter() - t0
        s = summarize_requests(reqs, wall)
        s.update(
            {
                "concurrency": c,
                "batch_size": c,
                "warmup_batches": 1,
                "gpu_mem_used_mb_peak": mem.peak_mb,
                "torch_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "all_requests_full_length": all(r["n_out"] == args.max_tokens for r in reqs),
            }
        )
        levels[str(c)] = s
        print(
            f"  c={c:>2} n={n_req} ttft p50/p95 {s['ttft_p50_ms']:.0f}/{s['ttft_p95_ms']:.0f} ms "
            f"tpot {s['tpot_mean_ms']:.2f} ms e2e p95 {s['e2e_p95_ms']:.0f} ms "
            f"{s['output_tokens_per_s']:.0f} tok/s {s['requests_per_s']:.2f} req/s",
            flush=True,
        )
    result = {
        "name": args.name,
        "provenance": provenance(),
        "config": {
            "engine": "hf_transformers_generate",
            "model": args.model,
            "adapter": args.adapter,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "batching": "static; concurrency c = batch size c, left padding",
            "generation": {k: v for k, v in gen.items() if k != "pad_token_id"},
            "prompt_source": f"native_prompt() of test[:{args.n_prompts}] (not scored)",
            "prompt_ids": ids,
            "requests_per_level": "max(64, 4*c), plus 1 warmup batch",
            "model_load_s": load_s,
        },  # fmt: skip
        "levels": levels,
    }
    with open(os.path.join(args.out_dir, f"bench_{args.name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
