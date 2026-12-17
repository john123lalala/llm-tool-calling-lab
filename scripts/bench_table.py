"""Render serving-benchmark JSON files as Markdown tables for RESULTS.md.

Usage: python scripts/bench_table.py results/bench_*.json
"""

import json
import sys


def f(v, d=0):
    return "-" if v is None else f"{v:.{d}f}"


def main() -> None:
    results = [json.load(open(p)) for p in sys.argv[1:]]
    out = ["| system | c | n | TTFT p50 / p95 (ms) | TPOT mean (ms) | E2E p50 / p95 (ms) | "
           "output tok/s | req/s | output len p50 / p95 | GPU mem peak (MB, all processes) |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in results:
        for c, s in r["levels"].items():
            ol = s.get("output_len")
            olen = f"{ol['p50']} / {ol['p95']}" if ol else "128 / 128"
            out.append(
                f"| {r['name']} | {c} | {s['n_requests']} | {f(s['ttft_p50_ms'])} / "
                f"{f(s['ttft_p95_ms'])} | {f(s['tpot_mean_ms'], 2)} | {f(s['e2e_p50_ms'])} / "
                f"{f(s['e2e_p95_ms'])} | {f(s['output_tokens_per_s'])} | "
                f"{f(s['requests_per_s'], 2)} | {olen} | {s.get('gpu_mem_used_mb_peak', '-')} |"
            )
    print("\n".join(out))


if __name__ == "__main__":
    main()
