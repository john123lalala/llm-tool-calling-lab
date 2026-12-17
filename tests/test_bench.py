import pytest

from llmlab.bench import pct, summarize_requests


def test_pct():
    assert pct([1, 2, 3, 4, 5], 50) == 3
    assert pct([], 50) is None


def test_summarize_requests():
    reqs = [{"ttft_s": 0.1, "e2e_s": 1.1, "n_out": 11}, {"ttft_s": 0.3, "e2e_s": 2.3, "n_out": 11}]
    s = summarize_requests(reqs, wall_s=2.0)
    assert s["n_requests"] == 2
    assert s["output_tokens_total"] == 22
    assert s["output_tokens_per_s"] == pytest.approx(11.0)
    assert s["requests_per_s"] == pytest.approx(1.0)
    assert s["tpot_mean_ms"] == pytest.approx(150.0)  # (100 ms + 200 ms) / 2 per token
    assert s["ttft_p50_ms"] == pytest.approx(200.0)
