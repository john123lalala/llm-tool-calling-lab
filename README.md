# LLM Tool-Calling Lab: fine-tuning, serving and agent evaluation on one GPU

Reproducible experiments on function calling with small Qwen2.5 models: a frozen evaluation set
and scorer, LoRA fine-tuning, a vLLM serving benchmark, a tool-using research agent on a
synthetic corpus, and sequence-level distillation, all run on a single 16 GB consumer GPU.

Every number below comes from a logged run in this repository (`results/*.json` records config,
seed, git commit, timestamp and library versions). Full tables, exact commands, failed runs and
caveats are in [RESULTS.md](RESULTS.md). Intervals are 95% bootstrap confidence intervals
(10,000 resamples); comparisons between systems use paired bootstrap on the same examples.

## Results at a glance

### 1. Evaluation set and baselines

Data: `Salesforce/xlam-function-calling-60k`, a fixed seeded split (test 1,000, val 499, train
58,365; train/val queries that duplicate a test query after normalization removed). Model: Qwen2.5-0.5B-Instruct, greedy
decoding. Metric: exact match of the multiset of calls after normalization (strict); "lenient"
treats an explicitly passed declared default as omitted.

| prompt format (test, n=1000) | valid output | tool selection | exact match (strict) | lenient |
|---|---|---|---|---|
| zero-shot JSON list | 0.047 [0.034, 0.060] | 0.037 | 0.025 [0.016, 0.035] | 0.025 |
| few-shot JSON list | 0.022 [0.013, 0.032] | 0.019 | 0.017 [0.009, 0.025] | 0.017 |
| Qwen native tool template | 0.987 [0.980, 0.993] | 0.922 | 0.651 [0.621, 0.680] | 0.682 |

The JSON-list formats fail almost entirely because the model omits the outer brackets; the
scoring rules were committed before any model ran and were not changed (a bracket-repair number is
reported in RESULTS.md as a labelled post-hoc diagnostic only).

### 2. LoRA fine-tuning

LoRA r=16 on all linear projections of the 0.5B model, loss on assistant tokens only, 58,339
training examples, 1 epoch (52 min, 7.0 GB peak VRAM). Checkpoint chosen on val; test run once.

| model (test, n=1000) | exact match (strict) | lenient |
|---|---|---|
| base, native template | 0.651 [0.621, 0.680] | 0.682 |
| + LoRA (58k examples) | 0.829 [0.805, 0.853] | 0.848 |
| paired difference | +0.178 [+0.150, +0.205] | |

Data-size curve on val (same hyperparameters, 1 epoch each, nested subsets):

![Val exact match versus training examples](docs/data_curve.png)

### 3. Serving benchmark (vLLM vs Hugging Face `generate`)

Correctness first: served through vLLM, the base and LoRA models score 0.667 and 0.844 on val
against 0.669 and 0.838 with HF. Speed runs started only after that check. Fixed 128 output tokens,
closed-loop streaming load, warmup excluded, same software stack for both engines.

| system | TPOT at c=1 | output tok/s at c=32 | TTFT p95 at c=32 |
|---|---|---|---|
| vLLM, base | 2.10 ms | 8,399 | 144 ms |
| vLLM, LoRA unmerged (two runs) | 2.81 / 2.86 ms | 6,224 / 6,256 | 253 / 199 ms |
| vLLM, LoRA merged into weights | 2.10 ms | 8,315 | 148 ms |
| HF `generate`, base (static batching) | 15.53 ms | 1,423 | 517 ms |

vLLM rows: the protocol-matched runs in `results/vllm_opt/` (one server start per variant, c=1
and c=32, then a natural-stop run). HF row: `results/bench_hf_base.json`. The first vLLM
benchmark runs (all concurrency levels 1-32, natural-stop runs) are reported in RESULTS.md.

Merging the adapter into the weights raises throughput at c=32 by about 33% over unmerged LoRA
(8,315 against about 6,240 tokens/s) and brings TPOT back to the base model's, with no accuracy
change (val 0.844). The trade-off: a merged model serves exactly one fine-tune, while unmerged
LoRA lets one base model serve many adapters chosen per request. Latency figures are
measurements, not intervals; run-to-run variation is reported in RESULTS.md.

### 4. Tool-using research agent

A fictional world generated from a seeded fact table (200 documents, aliases that defeat keyword
matching, gold answers and gold documents derived programmatically), 200 frozen test tasks.
Shared BM25 retrieval; Qwen2.5-3B-Instruct via vLLM tool calling; deterministic scoring.

| system (test, n=200) | task completion | multi-hop (n=70) | with 20% tool faults |
|---|---|---|---|
| closed book (control) | 0.145 [0.100, 0.195] | 0.014 | - |
| rule-based, no LLM | 0.495 [0.425, 0.565] | 0.029 | 0.485 |
| single LLM call over top-5 documents | 0.470 [0.400, 0.540] | 0.071 | 0.460 |
| agent A (naive) | 0.270 [0.210, 0.335] | 0.114 | 0.255 |
| agent B (revised prompt and loop) | 0.365 [0.300, 0.430] | 0.143 | 0.370 |

**Negative result:** neither agent beats single-shot retrieval overall (agent B minus single call:
-0.105 [-0.175, -0.035]). The agent helps only on multi-hop tasks (agent B minus rule-based:
+0.114 [+0.029, +0.214]), and at a low absolute level. The 3B model often answers from search
snippets without reading, or ends without a tool call.

### 5. Sequence-level distillation

The 3B model labels the same 7,997 training prompts used by a gold-label run; the 0.5B student is
trained with identical hyperparameters and steps, so only the label source differs. (A new
experiment run in December 2026.)

| model (test, n=1000) | exact match (strict) |
|---|---|
| student base | 0.651 [0.621, 0.680] |
| student, 8k teacher labels (distilled) | 0.726 [0.697, 0.754] |
| teacher, Qwen2.5-3B-Instruct | 0.758 [0.731, 0.784] |
| student, 8k gold labels | 0.765 [0.739, 0.791] |
| student, 58k gold labels | 0.829 [0.805, 0.853] |

**Negative result:** distillation is worse than gold labels (distilled minus gold-8k: -0.039
[-0.058, -0.021]) because the teacher is no better than the gold-trained student on this task
(only 76.8% of its training labels match gold). The student inherits teacher errors: it is wrong
on 78.1% of the teacher's wrong test tasks, against 65.7% for the gold-8k student.

## Method

- **Frozen test sets.** The xLAM split ids are committed in `data_splits/splits.json`; the agent
  corpus and tasks in `agent_world/` were committed before any system ran. Each model is
  evaluated on test once; all tuning and checkpoint selection use val (or the agent dev set).
- **Scoring rules before models.** Metrics and their unit tests (`src/llmlab/metrics.py`,
  `src/llmlab/agent_eval.py`) were committed before the first model run; protocols for
  Experiments 4 and 5 (`docs/exp4_protocol.md`, `docs/exp5_protocol.md`) were written before
  their test runs, including debugging budgets and the variants to compare.
- **Paired bootstrap** for every system comparison; per-metric n and 95% CIs.
- **Correctness before speed.** vLLM outputs were checked against HF on val (byte-identical
  outputs and metric agreement) before any throughput number was taken; compile and CUDA-graph
  time is recorded separately from TTFT.
- **Report everything.** Baselines, failed runs, negative results and post-hoc analyses (labelled
  as such) are all in RESULTS.md.

## Hardware and software

- NVIDIA RTX 5070 Ti, 16 GB (Blackwell, sm_120), Windows 11 + WSL2 Ubuntu; driver 620.67.01
  (CUDA 13.5 reported by nvidia-smi).
- Training and HF evaluation: Python 3.12.16, torch 2.11.0+cu128, transformers 5.27.1, peft
  0.22.0, datasets 5.2.0. bf16, PyTorch SDPA attention, no quantization.
- Serving and agent runs: vLLM 0.35.0 in a separate environment (torch 2.14.0+cu130, transformers
  5.25.1). The HF speed baseline ran in the same environment as vLLM.

## Reproducing

```bash
python -m venv ~/venvs/llm-lab && . ~/venvs/llm-lab/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers peft datasets matplotlib numpy pytest ruff && pip install -e .
hf auth login                      # xLAM is gated: accept its terms on Hugging Face first
pytest -q                          # metrics, split, prompts, SFT masking, agent scoring
python scripts/check_env.py
python scripts/eval_baseline.py --mode native --split val          # Experiment 1 (val)
python scripts/train_lora.py --config configs/lora_r16.json --run-name r16_full_e1   # Experiment 2
python scripts/vllm_server.py --name base                           # Experiment 3 (vLLM env)
python scripts/run_agent_eval.py --system agent_b --split dev       # Experiment 4 (vLLM env)
python scripts/gen_teacher.py --run-summary <run>/summary.json --out <labels.jsonl>  # Experiment 5
```

The exact command behind every table, including test runs, is listed next to the table in
[RESULTS.md](RESULTS.md). Large artifacts (venvs, Hugging Face cache, checkpoints, adapters,
teacher labels) live outside the repository.

## Repository layout

```
src/llmlab/      data split, prompts, metrics, SFT examples, BM25, agent systems, world generator
scripts/         evaluation, training, serving, benchmarking, agent runs, reports
tests/           pytest suite (metrics, split, prompts, masking, agent scoring and loop rules)
configs/         training configuration
data_splits/     frozen xLAM split ids
agent_world/     frozen synthetic corpus and tasks (Experiment 4)
results/         per-run JSON results, predictions (ids and model outputs), agent trajectories
docs/            protocols, dev log, data curve, commit map
RESULTS.md       full results, commands, failed runs, caveats
```

## Limitations

- One task family (single-turn function calling on xLAM) and small models (0.5B, 3B); results
  may not transfer to larger models or multi-turn tool use.
- The xLAM labels are used as ground truth; some contain type mismatches and style choices about
  optional arguments (audited and reported, not corrected).
- The agent benchmark is synthetic and small (200 test tasks); weak multi-hop results are probably
  related to model size, which was not tested. vLLM batching makes greedy agent runs not fully
  reproducible (11 of 200 tasks flipped on a repeat run).
- Serving numbers are from one GPU under WSL2 and one software stack; vLLM chose its Transformers
  modeling backend for Qwen2 in this version, and FlashInfer kernels were unavailable.
- Distillation used one teacher, one data size and one decoding setting.

## Data, models and licenses

- Code in this repository: MIT License (see [LICENSE](LICENSE)).
- Data: [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k),
  CC-BY-4.0 (Liu et al., "APIGen: Automated Pipeline for Generating Verifiable and Diverse
  Function-Calling Datasets", NeurIPS 2024 Datasets and Benchmarks Track, arXiv:2406.18518). The repository stores split ids, model outputs and a few
  short quoted examples, not the dataset. Third-party RapidAPI keys that appear in the dataset,
  and that models copied into their outputs, have been replaced by `REDACTED_RAPIDAPI_KEY`.
- Models: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0)
  and [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Qwen Research
  License; outputs of the 3B model in `results/` are for research use). No model weights or
  adapters are included.
- The history of this repository was rewritten once before publication (to redact those keys and
  remove a local configuration file); commit ids cited in RESULTS.md map to published commits via
  [docs/commit_map.txt](docs/commit_map.txt).

Implemented with the help of an AI coding assistant (Claude Code); every reported number comes
from logged runs in this repository.
