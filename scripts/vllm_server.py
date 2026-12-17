"""Start a vLLM OpenAI-compatible server, wait until ready, record startup timing.

Usage (runs until killed):
  python scripts/vllm_server.py --name base [--lora toolcall=/path/to/adapter] [--port 8000]
  python scripts/vllm_server.py --name x --parse-log <saved server log>   (parse only)

Writes ~/llm-lab-artifacts/vllm/<name>_startup.json: idle GPU memory before start, seconds until
/health is ready, and compile / CUDA-graph timings parsed from the server log. These are startup
costs and are never part of TTFT.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

from llmlab.bench import gpu_mem_used_mb
from llmlab.provenance import provenance

ART = os.path.expanduser("~/llm-lab-artifacts/vllm")
PATTERNS = {
    "torch_compile_s": r"torch\.compile and initial profiling/warmup run together took ([\d.]+) s",
    "dynamo_transform_s": r"Dynamo bytecode transform time: ([\d.]+) s",
    "graph_capture_s": r"Graph capturing finished in ([\d.]+) sec",
    "init_engine_s": r"init engine .*? took ([\d.]+) seconds",
    "model_load_s": r"Model loading took [\d.]+ Gi?B and ([\d.]+) seconds",
    "kv_cache_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "attention_backend": r"attention \|\s+\d+ \| (\w+)",
    "model_backend": r"Using (Transformers) modeling backend",
}


def parse_log(text: str) -> dict:
    parsed = {}
    for k, pat in PATTERNS.items():
        m = re.findall(pat, text)
        if m:
            v = m[-1].replace(",", "")
            parsed[k] = v if k in ("attention_backend", "model_backend") else float(v)
    return parsed


def server_cmd(args) -> list[str]:
    cmd = [
        os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", args.model,
        "--port", str(args.port), "--dtype", "bfloat16",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(args.max_model_len),
        "--generation-config", "vllm", "--no-enable-prefix-caching", "--seed", "0",
        "--model-impl", args.model_impl,
    ]  # fmt: skip
    if args.tool_parser:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", args.tool_parser]
    if args.served_model_name:
        cmd += ["--served-model-name", args.served_model_name]
    if args.lora:
        cmd += ["--enable-lora", "--max-lora-rank", str(args.max_lora_rank),
                "--lora-modules", args.lora]  # fmt: skip
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--lora", default=None, help="name=path")
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--model-impl", default="auto", choices=["auto", "vllm", "transformers"])
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--tool-parser", default=None, help="e.g. hermes")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--parse-log", default=None, help="only parse a saved server log and exit")
    args = ap.parse_args()
    if args.parse_log:
        print(
            json.dumps(
                {
                    "log": args.parse_log,
                    "provenance": provenance(),
                    "parsed_from_log": parse_log(open(args.parse_log).read()),
                },
                indent=2,
            )
        )
        return 0
    os.makedirs(ART, exist_ok=True)
    log_path = os.path.join(ART, f"{args.name}_server.log")
    idle = gpu_mem_used_mb()
    cmd = server_cmd(args)
    t0 = time.perf_counter()
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    ready = None
    while time.perf_counter() - t0 < args.timeout:
        if proc.poll() is not None:
            print(f"server exited with code {proc.returncode}; see {log_path}")
            return 1
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                if r.status == 200:
                    ready = time.perf_counter() - t0
                    break
        except OSError:
            pass
        time.sleep(1)
    if ready is None:
        proc.terminate()
        print("server did not become ready in time")
        return 1
    parsed = parse_log(open(log_path).read())
    info = {
        "name": args.name,
        "provenance": provenance(),
        "command": cmd,
        "gpu_mem_used_mb_idle_before_start": idle,
        "gpu_mem_used_mb_after_ready": gpu_mem_used_mb(),
        "seconds_until_ready": ready,
        "parsed_from_log": parsed,
        "server_pid": proc.pid,
        "log": log_path,
    }
    with open(os.path.join(ART, f"{args.name}_startup.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"READY {args.name} in {ready:.1f}s pid={proc.pid} {json.dumps(parsed)}", flush=True)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
