import os

import pytest

from llmlab.metrics import parse_output, score_example
from llmlab.sft import IGNORE, build_example

pytestmark = pytest.mark.skipif(
    not os.path.isdir(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct")
    ),
    reason="tokenizer not downloaded",
)

ROW = {
    "id": 1,
    "query": "Weather in Paris and the LCM of 12 and 15, please.",
    "tools": [
        {
            "name": "weather",
            "description": "Get weather.",
            "parameters": {
                "city": {"type": "str", "description": "City"},
                "units": {"type": "str, optional", "description": "", "default": "metric"},
            },
        },
        {
            "name": "lcm",
            "description": "Least common multiple.",
            "parameters": {"a": {"type": "int", "description": ""}, "b": {"type": "int"}},
        },
    ],
    "answers": [
        {"name": "weather", "arguments": {"city": "Paris"}},
        {"name": "lcm", "arguments": {"a": 12, "b": 15}},
    ],
}


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def test_prefix_is_native_prompt_tokens(tok):
    from llmlab.prompts import native_prompt

    ex = build_example(tok, ROW)
    p_ids = tok(native_prompt(tok, ROW), add_special_tokens=False)["input_ids"]
    assert ex["input_ids"][: len(p_ids)] == p_ids
    assert ex["n_prompt"] == len(p_ids)


def test_loss_only_on_assistant_tokens(tok):
    ex = build_example(tok, ROW)
    n = ex["n_prompt"]
    assert all(x == IGNORE for x in ex["labels"][:n])
    assert ex["labels"][n:] == ex["input_ids"][n:]
    target = tok.decode(ex["input_ids"][n:])
    assert target.startswith("<tool_call>") and target.endswith("</tool_call><|im_end|>")


def test_target_scores_perfectly_with_our_parser(tok):
    ex = build_example(tok, ROW)
    text = tok.decode(ex["input_ids"][ex["n_prompt"] :], skip_special_tokens=True)
    s = score_example(parse_output(text, "tool_call"), ROW["answers"], ROW["tools"])
    assert all(s.values())


def test_custom_answers_for_distillation(tok):
    other = [{"name": "lcm", "arguments": {"a": 3, "b": 4}}]
    ex = build_example(tok, ROW, answers=other)
    text = tok.decode(ex["input_ids"][ex["n_prompt"] :], skip_special_tokens=True)
    assert parse_output(text, "tool_call") == other


def test_build_example_text_matches_gold_rendering(tok):
    """Raw teacher text equal to the template's own rendering gives the same tokens as gold."""
    from llmlab.prompts import native_prompt
    from llmlab.sft import build_example, build_example_text, full_text

    row = ROW
    gold = build_example(tok, row)
    full = full_text(tok, row)
    prompt = native_prompt(tok, row)
    text = full[len(prompt) : full.index("<|im_end|>", len(prompt))]
    ex = build_example_text(tok, row, text)
    assert ex["input_ids"] == gold["input_ids"] and ex["labels"] == gold["labels"]
