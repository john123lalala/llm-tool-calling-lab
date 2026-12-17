"""Comparison table for the serving-optimization runs (Experiment 3 addendum).

Usage: python scripts/opt_table.py
Reads results/vllm_val_*.json, results/bench_vllm_*.json and results/vllm_opt/*.json.
"""

import json
import os

ROWS = [  # (label, val json, fixed128 bench json, natural bench json, protocol)
    ("base, model_impl=auto (first runs)", "results/vllm_val_base.json",
     "results/bench_vllm_base_fixed128.json", "results/bench_vllm_base_natural.json", "A"),
    ("base, --model-impl vllm", "results/vllm_opt/vllm_val_native_base.json",
     "results/vllm_opt/bench_vllm_native_base_fixed128.json",
     "results/vllm_opt/bench_vllm_native_base_natural.json", "B"),
    ("LoRA unmerged, model_impl=auto (first runs)", "results/vllm_val_lora.json",
     "results/bench_vllm_lora_fixed128.json", "results/bench_vllm_lora_natural.json", "A"),
    ("LoRA unmerged, --model-impl vllm", "results/vllm_opt/vllm_val_native_lora.json",
     "results/vllm_opt/bench_vllm_native_lora_fixed128.json",
     "results/vllm_opt/bench_vllm_native_lora_natural.json", "B"),
    ("LoRA unmerged, model_impl=auto (repeat)", "results/vllm_opt/vllm_val_lora_rep.json",
     "results/vllm_opt/bench_vllm_lora_rep_fixed128.json",
     "results/vllm_opt/bench_vllm_lora_rep_natural.json", "B"),
    ("LoRA merged into weights, --model-impl vllm", "results/vllm_opt/vllm_val_native_merged.json",
     "results/vllm_opt/bench_vllm_native_merged_fixed128.json",
     "results/vllm_opt/bench_vllm_native_merged_natural.json", "B"),
]  # fmt: skip


def lv(path: str, c: str) -> dict:
    return json.load(open(path))["levels"][c]


def main() -> None:
    out = ["| variant | protocol | val arg_exact | c=1 TPOT (ms) | c=1 TTFT p50 (ms) | "
           "c=32 output tok/s | c=32 TTFT p95 (ms) | natural c=16 req/s | natural c=16 TPOT (ms) "
           "| natural c=16 E2E p95 (ms) |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, val, fx, nat, proto in ROWS:
        if not all(os.path.exists(p) for p in (val, fx, nat)):
            continue
        a = json.load(open(val))["metrics"]["all"]["arg_exact"]["mean"]
        c1, c32, n16 = lv(fx, "1"), lv(fx, "32"), lv(nat, "16")
        out.append(
            f"| {label} | {proto} | {a:.3f} | {c1['tpot_mean_ms']:.2f} | {c1['ttft_p50_ms']:.0f} | "
            f"{c32['output_tokens_per_s']:.0f} | {c32['ttft_p95_ms']:.0f} | "
            f"{n16['requests_per_s']:.1f} | {n16['tpot_mean_ms']:.2f} | {n16['e2e_p95_ms']:.0f} |"
        )
    print("\n".join(out))


if __name__ == "__main__":
    main()
