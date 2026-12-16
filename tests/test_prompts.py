import json
import os

import pytest

from llmlab.prompts import (
    format_answer,
    json_messages,
    python_type_to_schema,
    select_few_shot,
    tool_to_json_schema,
)

ROW = {
    "id": 7,
    "query": "Find cafes in Paris",
    "tools": [
        {
            "name": "places",
            "description": "Find places.",
            "parameters": {
                "city": {"type": "str", "description": "City"},
                "limit": {"type": "int, optional", "description": "Max", "default": 5},
                "kind": {"type": "str", "description": "Kind", "default": "cafe"},
            },
        }
    ],
    "answers": [{"name": "places", "arguments": {"city": "Paris"}}],
}


def test_type_conversion():
    assert python_type_to_schema("str") == {"type": "string"}
    assert python_type_to_schema("int") == {"type": "integer"}
    assert python_type_to_schema("float") == {"type": "number"}
    assert python_type_to_schema("bool") == {"type": "boolean"}
    assert python_type_to_schema("List[int]") == {"type": "array", "items": {"type": "integer"}}
    assert python_type_to_schema("List[List[str]]") == {
        "type": "array",
        "items": {"type": "array", "items": {"type": "string"}},
    }
    assert python_type_to_schema("Tuple[float, float]") == {
        "type": "array",
        "items": {"type": "number"},
    }
    assert python_type_to_schema("List[Union[int, float]]") == {
        "type": "array",
        "items": {"type": "number"},
    }
    assert python_type_to_schema("Dict") == {"type": "object"}
    assert python_type_to_schema("List") == {"type": "array"}
    assert python_type_to_schema("set") == {"type": "array"}
    assert python_type_to_schema("Callable[[float], float]") == {"type": "string"}
    assert python_type_to_schema("weird") == {}


def test_tool_to_json_schema_required_and_defaults():
    s = tool_to_json_schema(ROW["tools"][0])
    assert s["type"] == "function" and s["function"]["name"] == "places"
    p = s["function"]["parameters"]
    assert p["required"] == ["city"]  # optional and defaulted params are not required
    assert p["properties"]["limit"] == {"type": "integer", "description": "Max", "default": 5}
    assert p["properties"]["kind"]["default"] == "cafe"


def test_inline_default_in_type_string():
    t = {"name": "t", "parameters": {"u": {"type": "str, default='elonmusk'", "description": ""}}}
    p = tool_to_json_schema(t)["function"]["parameters"]
    assert p["properties"]["u"]["type"] == "string"


def test_json_messages_contains_tools_and_query():
    msgs = json_messages(ROW)
    assert msgs[0]["role"] == "system" and msgs[1] == {"role": "user", "content": ROW["query"]}
    assert json.dumps(ROW["tools"]) in msgs[0]["content"]
    assert "Examples" not in msgs[0]["content"]


def test_few_shot_selection_deterministic():
    rows = {}
    for i in range(10):
        n = i % 3 + 1
        rows[i] = dict(ROW, id=i, answers=[ROW["answers"][0]] * n)
    shots = select_few_shot(rows, list(range(10)))
    assert [s["id"] for s in shots] == [0, 1, 2]
    msgs = json_messages(ROW, shots)
    assert "Example 3" in msgs[0]["content"]
    assert format_answer(shots[2]["answers"]) in msgs[0]["content"]


TOK = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.mark.skipif(
    not os.path.isdir(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct")
    ),
    reason="tokenizer not downloaded",
)
def test_native_template_renders_tools():
    from transformers import AutoTokenizer

    from llmlab.prompts import native_prompt

    tok = AutoTokenizer.from_pretrained(TOK)
    text = native_prompt(tok, ROW)
    assert "<tools>" in text and '"places"' in text and ROW["query"] in text
    assert text.rstrip().endswith("assistant")
