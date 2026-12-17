"""Build supervised fine-tuning examples in Qwen's native tool-call format.

The prompt is exactly llmlab.prompts.native_prompt(row); the target is the assistant turn that
the same chat template renders from the gold calls. Loss is computed only on the assistant
tokens, up to and including <|im_end|>.
"""

from __future__ import annotations

from llmlab.prompts import native_prompt, tool_to_json_schema

IGNORE = -100


def assistant_message(answers: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in answers
        ],
    }


def full_text(tokenizer, row: dict, answers: list[dict] | None = None) -> str:
    tools = [tool_to_json_schema(t) for t in row["tools"]]
    msgs = [
        {"role": "user", "content": row["query"]},
        assistant_message(answers if answers is not None else row["answers"]),
    ]
    return tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False)


def build_example(tokenizer, row: dict, answers: list[dict] | None = None) -> dict:
    """Returns {"input_ids", "labels", "n_prompt", "n_target"}. answers defaults to gold;
    distillation passes teacher outputs instead."""
    prompt = native_prompt(tokenizer, row)
    full = full_text(tokenizer, row, answers)
    if not full.startswith(prompt):
        raise ValueError(f"template prefix mismatch for id {row.get('id')}")
    end_tok = "<|im_end|>"
    end = full.index(end_tok, len(prompt)) + len(end_tok)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full[:end], add_special_tokens=False)["input_ids"]
    if ids[: len(p_ids)] != p_ids:
        raise ValueError(f"token boundary mismatch for id {row.get('id')}")
    labels = [IGNORE] * len(p_ids) + ids[len(p_ids) :]
    return {
        "input_ids": ids,
        "labels": labels,
        "n_prompt": len(p_ids),
        "n_target": len(ids) - len(p_ids),
    }


def build_example_text(tokenizer, row: dict, text: str) -> dict:
    """Sequence-level distillation: the target is the teacher's raw generated text (exactly as
    generated after native_prompt) followed by <|im_end|>. Same masking as build_example."""
    prompt = native_prompt(tokenizer, row)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(prompt + text + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if ids[: len(p_ids)] != p_ids:
        raise ValueError(f"token boundary mismatch for id {row.get('id')}")
    labels = [IGNORE] * len(p_ids) + ids[len(p_ids) :]
    return {"input_ids": ids, "labels": labels, "n_prompt": len(p_ids),
            "n_target": len(ids) - len(p_ids)}  # fmt: skip
