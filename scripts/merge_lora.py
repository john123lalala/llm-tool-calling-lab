"""Merge a LoRA adapter into the base weights (bf16) and save a plain model directory.

Usage:
  python scripts/merge_lora.py --adapter ~/llm-lab-artifacts/runs/r16_full_e1/ckpt_step_3647 \
      --out ~/llm-lab-artifacts/merged/r16_full_e1_step3647

The merge W' = W + (alpha / r) * B @ A is computed by peft's merge_and_unload() on bf16 weights,
so W' is rounded to bf16; outputs can differ slightly from the unmerged adapter.
"""

import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmlab.provenance import provenance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    adapter, out = os.path.expanduser(args.adapter), os.path.expanduser(args.out)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(out)
    info = {"provenance": provenance(), "base": args.model, "adapter": adapter, "out": out,
            "dtype": "bfloat16", "method": "peft merge_and_unload"}  # fmt: skip
    with open(os.path.join(out, "merge_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("merged ->", out)


if __name__ == "__main__":
    main()
