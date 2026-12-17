# Experiment 5 protocol: sequence-level distillation (December 2026)

This is a **new experiment run in December 2026** on Qwen2.5 models and the xLAM data. It is not
related to, and its numbers must never be attached to, the Summer 2025 distillation project
(Llama-8B DPO distilled into TinyLlama).

Written and committed before the teacher generates any label or any student is trained.

## Models and data
- Teacher: Qwen2.5-3B-Instruct, bf16, served by vLLM 0.35.0 (`--generation-config vllm`, no
  prefix caching, seed 0), `/v1/completions` with the exact `native_prompt()` string the student
  sees (built with the student tokenizer; the 3B and 0.5B chat templates and vocabularies were
  checked to be identical). Greedy (temperature 0, top_p 1, repetition_penalty 1), 384 max new
  tokens: the same settings as every Experiment 1-3 evaluation.
- Student: Qwen2.5-0.5B-Instruct, LoRA with `configs/lora_r16.json`, unchanged.
- Training prompts: exactly the 7,997 prompts of the gold-8k run `r16_n8000_e1` (seed-42 shuffle
  of train, first 8,000, 3 dropped for length on gold). `gen_teacher.py` recomputes the ids and
  checks them against that run's `train_ids_sha256`.

## Teacher first
1. Teacher on val (499): arg_exact strict and lenient, json_valid (= the share of outputs that
   parse into well-formed tool calls). Reported before any student is trained.
2. Teacher answers the 7,997 training prompts. Reported: parsable share, truncated share, and
   (report only, never used) agreement with gold.

## Labels and students
Target = the teacher's raw generated text followed by `<|im_end|>` (sequence-level KD; the
teacher's own formatting is kept). Loss on assistant tokens only, as before.
- **D-all:** all 7,997 teacher outputs. Same config, 1 epoch, so the same 500 steps as gold-8k.
  The only difference from gold-8k is the label source (batch composition can differ slightly
  because batches are length-bucketed and teacher answers have different lengths).
- **D-parsable:** only the teacher outputs that parse into well-formed tool calls (decided from
  the output alone, never from gold). Same config, 1 epoch over the kept examples, so fewer
  steps; the number is reported.

## Selection and test (each model on test once)
- Each student is evaluated on val at its final checkpoint only, with the same HF evaluation as
  Experiments 1-2 (`eval_baseline.py --format native`, greedy, 384 tokens). The higher val strict
  arg_exact is selected; an exact tie selects D-all.
- Test, once each: the selected distilled student (HF), the gold-8k student `r16_n8000_e1`
  step 500 (HF), and the teacher (vLLM, as on val). Reported in one table with the existing
  test numbers: base 0.651 and gold-full 0.829. Paired bootstrap: distilled vs gold-8k,
  distilled vs base, teacher vs gold-full.
- Note: the teacher is scored through vLLM, the students through HF. Experiment 3 measured the
  two engines to agree on this task (0.667 vs 0.669 on val for the 0.5B base model).

## Error inheritance (test)
- Overlap of error sets: among tasks the teacher gets wrong, the share the distilled student
  also gets wrong, compared with the same share for the gold-8k student (which never saw teacher
  output) as the reference for "errors that are just hard".
- Among the distilled student's errors, the share where the teacher is also wrong.
- Copying: on tasks where both teacher and distilled student are wrong, the share where the
  student's parsed calls equal the teacher's (after the same normalization as the metric).
