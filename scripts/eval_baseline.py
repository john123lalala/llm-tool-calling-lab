"""Evaluate a model on the function-calling eval set with HF Transformers generate (greedy).

Usage:
  python scripts/eval_baseline.py --mode zeroshot --split test
  python scripts/eval_baseline.py --mode fewshot  --split test
  python scripts/eval_baseline.py --mode native   --split test
  python scripts/eval_baseline.py --mode zeroshot --split val --limit 32 --name smoke_zeroshot

Predictions are appended to results/preds/<name>.jsonl (resumable); the scored summary goes to
results/<name>.json. A finished test run is never overwritten (test is evaluated once).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmlab.data import load_rows, load_splits
from llmlab.metrics import (
    POSTHOC_NOTE,
    aggregate,
    parse_output,
    posthoc_wrap_brackets,
    score_example,
)
from llmlab.prompts import SYSTEM_INSTRUCTIONS, json_prompt, native_prompt, select_few_shot
from llmlab.provenance import provenance

MODES = {"zeroshot": "json", "fewshot": "json", "native": "tool_call"}


def build_prompts(tok, rows, ids, mode, shots):
    if mode == "native":
        return {i: native_prompt(tok, rows[i]) for i in ids}
    return {i: json_prompt(tok, rows[i], shots if mode == "fewshot" else None) for i in ids}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="optional PEFT adapter path")
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N ids only (partial run)")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    model_tag = (args.adapter or args.model).rstrip("/").split("/")[-1]
    name = args.name or f"{args.split}_{model_tag}_{args.mode}"
    out_json = os.path.join(args.out_dir, f"{name}.json")
    pred_path = os.path.join(args.out_dir, "preds", f"{name}.jsonl")
    if args.split == "test" and os.path.exists(out_json):
        print(f"{out_json} exists: test is evaluated once per model. Refusing to rerun.")
        return 1
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)

    rows = load_rows()
    splits = load_splits()
    ids = splits[args.split][: args.limit] if args.limit else splits[args.split]
    shots = select_few_shot(rows, splits["train"]) if args.mode == "fewshot" else None

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).to("cuda")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    gen_kwargs = dict(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tok.pad_token_id,
    )

    done = {}
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r
    todo = [i for i in ids if i not in done]
    prompts = build_prompts(tok, rows, todo, args.mode, shots)
    lens = {i: len(tok(prompts[i])["input_ids"]) for i in todo}
    todo.sort(key=lambda i: -lens[i])  # longest first: OOM shows up early
    print(f"{name}: {len(ids)} ids, {len(done)} already done, {len(todo)} to run")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    eos_ids = set(model.generation_config.eos_token_id or []) | {tok.eos_token_id}
    with open(pred_path, "a") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            enc = tok([prompts[i] for i in batch], return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1] :]
            for i, seq in zip(batch, new, strict=True):
                seq = seq.tolist()
                n_out = next((k + 1 for k, t in enumerate(seq) if t in eos_ids), None)
                truncated = n_out is None
                n_out = len(seq) if truncated else n_out
                text = tok.decode(seq[:n_out], skip_special_tokens=True)
                rec = {"id": i, "output": text, "prompt_tokens": lens[i],
                       "output_tokens": n_out, "truncated": truncated}  # fmt: skip
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[i] = rec
            f.flush()
            n = b + len(batch)
            el = time.perf_counter() - t0
            if (b // args.batch_size) % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {el:.0f}s  eta {el / n * (len(todo) - n):.0f}s")
    wall = time.perf_counter() - t0

    fmt = MODES[args.mode]
    scored = []
    for i in ids:
        r = rows[i]
        s = score_example(parse_output(done[i]["output"], fmt), r["answers"], r["tools"])
        scored.append({**s, "id": i, "n_gold_calls": len(r["answers"])})
    posthoc = None
    if fmt == "json":
        ph_scored, n_repaired = [], 0
        for i in ids:
            r = rows[i]
            parsed, repaired = posthoc_wrap_brackets(done[i]["output"])
            n_repaired += repaired
            s = score_example(parsed, r["answers"], r["tools"])
            ph_scored.append({**s, "n_gold_calls": len(r["answers"])})
        posthoc = {
            "note": POSTHOC_NOTE,
            "n_repaired": n_repaired,
            "metrics": aggregate(ph_scored),
        }
    result = {
        "name": name,
        "provenance": provenance(),
        "config": {
            "model": args.model,
            "adapter": args.adapter,
            "mode": args.mode,
            "output_format": fmt,
            "split": args.split,
            "n_examples": len(ids),
            "partial": args.limit is not None,
            "limit": args.limit,
            "few_shot_ids": [s["id"] for s in shots] if shots else None,
            "system_instructions": SYSTEM_INSTRUCTIONS if fmt == "json" else None,
            "generation": {k: v for k, v in gen_kwargs.items() if k != "pad_token_id"},
            "batch_size": args.batch_size,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "bootstrap": {"n_boot": 10000, "seed": 0, "ci": 0.95},
            "split_seed": splits["seed"],
        },
        "metrics": aggregate(scored),
        "posthoc_diagnostic": posthoc,
        "truncated": sum(done[i]["truncated"] for i in ids),
        "runtime": {
            "wall_seconds_this_run": wall,
            "examples_this_run": len(todo),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
        "per_example": scored,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    a = result["metrics"]["all"]
    print(
        f"{name}: n={len(ids)} "
        + " ".join(f"{m}={a[m]['mean']:.3f}" for m in a)
        + f" truncated={result['truncated']} peak_vram={result['runtime']['peak_vram_gb']:.1f}GB"
    )
    if posthoc:
        p = posthoc["metrics"]["all"]
        print(
            f"  [post-hoc diagnostic, not a metric] repaired={posthoc['n_repaired']} "
            + " ".join(f"{m}={p[m]['mean']:.3f}" for m in p)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
