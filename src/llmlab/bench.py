"""Small helpers shared by the serving benchmarks."""

from __future__ import annotations

import subprocess
import threading
import time

import numpy as np


def pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if xs else None


def summarize_requests(reqs: list[dict], wall_s: float) -> dict:
    """reqs: dicts with ttft_s, e2e_s, n_out. TPOT excludes the first token."""
    ttft = [r["ttft_s"] for r in reqs]
    e2e = [r["e2e_s"] for r in reqs]
    tpot = [(r["e2e_s"] - r["ttft_s"]) / (r["n_out"] - 1) for r in reqs if r["n_out"] > 1]
    n_out = sum(r["n_out"] for r in reqs)
    return {
        "n_requests": len(reqs),
        "ttft_p50_ms": 1e3 * pct(ttft, 50),
        "ttft_p95_ms": 1e3 * pct(ttft, 95),
        "tpot_mean_ms": 1e3 * float(np.mean(tpot)) if tpot else None,
        "tpot_p50_ms": 1e3 * pct(tpot, 50),
        "tpot_p95_ms": 1e3 * pct(tpot, 95),
        "e2e_p50_ms": 1e3 * pct(e2e, 50),
        "e2e_p95_ms": 1e3 * pct(e2e, 95),
        "output_tokens_total": n_out,
        "output_tokens_per_s": n_out / wall_s,
        "requests_per_s": len(reqs) / wall_s,
        "wall_s": wall_s,
    }


def gpu_mem_used_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


class GpuMemSampler:
    """Polls nvidia-smi in a thread; .peak_mb is the max total GPU memory used (all processes)."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.peak_mb: int | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            m = gpu_mem_used_mb()
            if m is not None and (self.peak_mb is None or m > self.peak_mb):
                self.peak_mb = m
            time.sleep(self.interval_s)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
