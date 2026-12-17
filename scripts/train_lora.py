"""LoRA SFT of Qwen2.5-0.5B-Instruct in the native tool-call format.

Usage:
  python scripts/train_lora.py --config configs/lora_r16.json --run-name r16_full \
      [--n-train N] [--epochs E] [--max-steps S]

Outputs go to ~/llm-lab-artifacts/runs/<run-name>/ (never into the repo while running):
  log.jsonl (loss curve), ckpt_step_<N>/ (adapters at fixed fractions of training),
  last/ (resume state), summary.json. Rerunning the same command resumes from last/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmlab.data import load_rows, load_splits
from llmlab.provenance import provenance
from llmlab.sft import IGNORE, build_example, build_example_text

ART = os.path.expanduser("~/llm-lab-artifacts/runs")


def make_batches(lengths: list[int], batch_size: int, seed: int) -> list[list[int]]:
    """Length-grouped random batches of indices, deterministic in seed."""
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    group = batch_size * 64
    batches = []
    for g in range(0, len(idx), group):
        chunk = sorted(idx[g : g + group], key=lambda i: lengths[i])
        batches += [chunk[b : b + batch_size] for b in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(examples: list[dict], pad_id: int) -> dict:
    n = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    lab = torch.full((len(examples), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(examples), n), dtype=torch.long)
    for k, e in enumerate(examples):
        m = len(e["input_ids"])
        ids[k, :m] = torch.tensor(e["input_ids"])
        lab[k, :m] = torch.tensor(e["labels"])
        att[k, :m] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def target_loss(peft_model, batch: dict) -> tuple[torch.Tensor, int]:
    """Cross-entropy on assistant tokens only; lm_head is applied only at those positions."""
    lm = peft_model.base_model.model  # Qwen2ForCausalLM with LoRA layers injected
    h = lm.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).last_hidden_state
    y = batch["labels"][:, 1:]
    mask = y != IGNORE
    logits = lm.lm_head(h[:, :-1][mask]).float()
    return F.cross_entropy(logits, y[mask]), int(mask.sum())


@torch.no_grad()
def eval_loss(model, examples: list[dict], pad_id: int, bs: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    for b in range(0, len(order), bs):
        batch = {
            k: v.cuda()
            for k, v in collate([examples[i] for i in order[b : b + bs]], pad_id).items()
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, cnt = target_loss(model, batch)
        tot += loss.item() * cnt
        n += cnt
    model.train()
    return tot / n


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (pilot runs)")
    ap.add_argument(
        "--teacher-labels",
        default=None,
        help="jsonl of {id, text, parsable}: train on teacher text instead of gold",
    )
    ap.add_argument(
        "--label-filter",
        default="all",
        choices=["all", "parsable"],
        help="with --teacher-labels: keep all outputs, or only parsable ones",
    )
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.n_train is not None:
        cfg["n_train"] = args.n_train
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    out = os.path.join(ART, args.run_name)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    rows = load_rows()
    splits = load_splits()
    train_ids = list(splits["train"])
    random.Random(cfg["seed"]).shuffle(train_ids)
    if cfg["n_train"]:
        train_ids = train_ids[: cfg["n_train"]]

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    examples, dropped = [], []
    for i in train_ids:
        ex = build_example(tok, rows[i])
        if len(ex["input_ids"]) > cfg["max_len"]:
            dropped.append(i)
            continue
        examples.append(ex)
    used_ids = [i for i in train_ids if i not in set(dropped)]
    label_info = {"label_source": "gold"}
    if args.teacher_labels:
        # Same prompts as the gold run (ids chosen and length-filtered on gold, as above); only
        # the target text changes.
        teacher = {r["id"]: r for r in map(json.loads, open(args.teacher_labels))}
        missing = [i for i in used_ids if i not in teacher]
        if missing:
            raise SystemExit(f"teacher labels missing for {len(missing)} ids")
        keep = [i for i in used_ids if args.label_filter == "all" or teacher[i]["parsable"]]
        examples, over = [], []
        for i in keep:
            ex = build_example_text(tok, rows[i], teacher[i]["text"])
            if len(ex["input_ids"]) > cfg["max_len"]:
                over.append(i)
                continue
            examples.append(ex)
        label_info = {"label_source": "teacher", "teacher_labels": args.teacher_labels,
                      "label_filter": args.label_filter, "n_prompts_gold_run": len(used_ids),
                      "n_removed_by_filter": len(used_ids) - len(keep),
                      "n_dropped_teacher_over_max_len": len(over)}  # fmt: skip
        used_ids = [i for i in keep if i not in set(over)]
    val_examples = [build_example(tok, rows[i]) for i in splits["val"]]
    lengths = [len(e["input_ids"]) for e in examples]

    batches_per_epoch = math.ceil(len(examples) / cfg["batch_size"])
    total = math.ceil(batches_per_epoch * cfg["epochs"])
    schedule = []
    ep = 0
    while len(schedule) < total:
        schedule += make_batches(lengths, cfg["batch_size"], cfg["seed"] + ep)
        ep += 1
    schedule = schedule[:total]
    warmup = max(1, int(cfg["warmup_ratio"] * total))
    ckpt_steps = sorted({max(1, round(f * total)) for f in cfg["checkpoint_fractions"]})
    stop_at = min(total, args.max_steps) if args.max_steps else total

    torch.cuda.set_per_process_memory_fraction(cfg.get("max_vram_fraction", 1.0))
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).cuda()
    if cfg["grad_checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    last = os.path.join(out, "last")
    start = 0
    if os.path.exists(os.path.join(last, "state.pt")):
        model = PeftModel.from_pretrained(base, last, is_trainable=True)
        state = torch.load(os.path.join(last, "state.pt"), weights_only=False)
        start = state["step"]
    else:
        lcfg = LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
        state = None
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if state:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    prior_wall = state["wall"] if state else 0.0

    print(
        f"{args.run_name}: n_train={len(examples)} (dropped {len(dropped)} > max_len) "
        f"steps={total} stop_at={stop_at} ckpts={ckpt_steps} trainable={trainable:,} "
        f"resume_from={start}"
    )

    def save_state(step: int, wall: float) -> None:
        model.save_pretrained(last)
        torch.save(
            {"step": step, "optimizer": opt.state_dict(), "wall": wall,
             "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()},
            os.path.join(last, "state.pt"),
        )  # fmt: skip

    # Memory preflight: forward+backward on the batch with the most tokens, no optimizer step.
    # RNG state is saved and restored, so training is identical with or without it.
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    worst = max(schedule, key=lambda b: len(b) * max(lengths[i] for i in b))
    torch.cuda.reset_peak_memory_stats()
    pb = {k: v.cuda() for k, v in collate([examples[i] for i in worst], tok.pad_token_id).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        target_loss(model, pb)[0].backward()
    opt.zero_grad(set_to_none=True)
    del pb
    preflight_vram = torch.cuda.max_memory_allocated() / 1e9
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    print(
        f"  preflight: worst batch {len(worst)}x{max(lengths[i] for i in worst)} tokens, "
        f"peak {preflight_vram:.2f} GB"
    )

    torch.cuda.reset_peak_memory_stats()
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.perf_counter()
    win_loss, win_n, win_tok, win_t = 0.0, 0, 0, time.perf_counter()
    for step in range(start, stop_at):
        batch = collate([examples[i] for i in schedule[step]], tok.pad_token_id)
        real_tokens = int(batch["attention_mask"].sum())
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, warmup, cfg["lr"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = target_loss(model, batch)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        win_loss += loss.item()
        win_n += 1
        win_tok += real_tokens
        s = step + 1
        if s % cfg["log_every"] == 0 or s == stop_at:
            now = time.perf_counter()
            el = prior_wall + now - t0
            rec = {
                "step": s,
                "loss": win_loss / win_n,
                "lr": opt.param_groups[0]["lr"],
                "grad_norm": float(gnorm),
                "tokens_per_s": win_tok / (now - win_t),
                "elapsed_s": el,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if s % (cfg["log_every"] * 10) == 0 or s == stop_at:
                eta = (now - t0) / (s - start) * (stop_at - s)
                print(
                    f"  step {s}/{stop_at} loss {rec['loss']:.4f} "
                    f"{rec['tokens_per_s']:.0f} tok/s vram {rec['peak_vram_gb']:.1f}GB "
                    f"eta {eta / 60:.1f} min"
                )
            win_loss, win_n, win_tok, win_t = 0.0, 0, 0, time.perf_counter()
        if s in ckpt_steps:
            vl = eval_loss(model, val_examples, tok.pad_token_id, cfg["batch_size"])
            model.save_pretrained(os.path.join(out, f"ckpt_step_{s}"))
            log.write(json.dumps({"step": s, "val_loss": vl, "checkpoint": True}) + "\n")
            log.flush()
            print(f"  checkpoint step {s}: val_loss {vl:.4f}")
        if s % cfg["save_every"] == 0 or s == stop_at:
            save_state(s, prior_wall + time.perf_counter() - t0)
    wall = prior_wall + time.perf_counter() - t0

    summary = {
        "run_name": args.run_name,
        "provenance": provenance(),
        "config": cfg,
        "n_train_requested": cfg["n_train"],
        "n_train_used": len(examples),
        "n_dropped_over_max_len": len(dropped),
        "dropped_ids": dropped,
        **label_info,
        "train_ids_sha256": hashlib.sha256(json.dumps(used_ids).encode()).hexdigest(),
        "train_tokens_total": sum(lengths),
        "steps_total": total,
        "steps_done": stop_at,
        "partial": stop_at < total,
        "checkpoint_steps": ckpt_steps,
        "trainable_params": trainable,
        "total_params": total_params,
        "wall_seconds": wall,
        "peak_vram_gb_this_session": torch.cuda.max_memory_allocated() / 1e9,
        "preflight_worst_batch_peak_vram_gb": preflight_vram,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {stop_at}/{total} steps, wall {wall / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
