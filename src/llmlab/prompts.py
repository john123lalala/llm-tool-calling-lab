"""Prompt formats shared by every system.

- "json" format (zero-shot / few-shot / SFT): system message with instructions and the tool
  definitions as JSON, user message with the query, answer = JSON list of {"name", "arguments"}.
- "native" format: Qwen's own tool-calling chat template (apply_chat_template(tools=...)), with
  xLAM's Python-style types converted to JSON Schema; answers come back as <tool_call> blocks.
"""

from __future__ import annotations

import json
import re
from typing import Any

SYSTEM_INSTRUCTIONS = (
    "You are a function-calling assistant. You can use the tools listed below. "
    "Given the user's query, respond with ONLY a JSON list of tool calls, where each call is "
    '{"name": <tool name>, "arguments": {<argument name>: <value>}}. '
    "Do not write any other text."
)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def format_answer(answers: list[dict]) -> str:
    """The training/target string for the json format."""
    return dumps(answers)


def system_message(tools: list[dict], shots: list[dict] | None = None) -> str:
    parts = [SYSTEM_INSTRUCTIONS, "", "Tools:", dumps(tools)]
    if shots:
        parts += ["", "Examples:"]
        for i, s in enumerate(shots, 1):
            parts += [
                "",
                f"Example {i}",
                f"Tools: {dumps(s['tools'])}",
                f"Query: {s['query']}",
                f"Answer: {format_answer(s['answers'])}",
            ]
    return "\n".join(parts)


def json_messages(row: dict, shots: list[dict] | None = None) -> list[dict]:
    return [
        {"role": "system", "content": system_message(row["tools"], shots)},
        {"role": "user", "content": row["query"]},
    ]


def select_few_shot(
    rows: dict[int, dict], train_ids: list[int], max_tools_chars: int = 600
) -> list[dict]:
    """First train examples (in split order) with 1, 2 and 3 gold calls and short tool lists."""
    shots = []
    for k in (1, 2, 3):
        for i in train_ids:
            r = rows[i]
            if len(r["answers"]) == k and len(dumps(r["tools"])) <= max_tools_chars:
                shots.append(r)
                break
    assert len(shots) == 3, "could not find few-shot examples"
    return shots


# ---------------------------------------------------------------- xLAM -> JSON Schema

_SIMPLE = {
    "str": {"type": "string"},
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "dict": {"type": "object"},
    "list": {"type": "array"},
    "set": {"type": "array"},
    "tuple": {"type": "array"},
    "any": {},
}


def _split_top(s: str) -> list[str]:
    """Split 'a, List[b, c], d' on top-level commas."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def python_type_to_schema(t: str) -> dict:
    """Convert a Python-style type string ('List[int]', 'Tuple[float, float]', ...) to JSON Schema.
    Unknown types map to {} (any)."""
    t = t.strip()
    m = re.fullmatch(r"(\w+)\s*\[(.*)\]", t)
    if not m:
        low = t.lower()
        if low.startswith("callable"):
            return {"type": "string"}
        return dict(_SIMPLE.get(low, {}))
    head, inner = m.group(1).lower(), m.group(2)
    args = _split_top(inner)
    if head in ("list", "set", "sequence"):
        item = python_type_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item} if item else {"type": "array"}
    if head == "tuple":
        items = [python_type_to_schema(a) for a in args if a != "..."]
        uniq = {json.dumps(i, sort_keys=True) for i in items}
        if len(uniq) == 1:
            return {"type": "array", "items": items[0]}
        return {"type": "array"}
    if head == "union" or head == "optional":
        types = [python_type_to_schema(a) for a in args]
        if all(x.get("type") in ("integer", "number") for x in types):
            return {"type": "number"}
        return {"anyOf": types}
    if head == "dict":
        return {"type": "object"}
    if head == "callable":
        return {"type": "string"}
    return {}


def param_to_schema(spec: dict) -> tuple[dict, bool]:
    """Returns (property schema, required?)."""
    type_str = str(spec.get("type", ""))
    pieces = _split_top(type_str)
    base = pieces[0] if pieces else ""
    optional = any(p.strip().startswith("optional") for p in pieces[1:])
    prop = python_type_to_schema(base)
    if spec.get("description"):
        prop["description"] = spec["description"]
    if "default" in spec:
        prop["default"] = spec["default"]
    required = not optional and "default" not in spec
    return prop, required


def tool_to_json_schema(tool: dict) -> dict:
    params = tool.get("parameters") or {}
    if isinstance(params, dict) and "properties" in params:  # already JSON-Schema-like
        schema = params
    else:
        props, req = {}, []
        for name, spec in params.items():
            if not isinstance(spec, dict):
                continue
            props[name], is_req = param_to_schema(spec)
            if is_req:
                req.append(name)
        schema = {"type": "object", "properties": props, "required": req}
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": schema,
        },
    }


def native_prompt(tokenizer, row: dict) -> str:
    """Prompt text using Qwen's built-in tool template."""
    tools = [tool_to_json_schema(t) for t in row["tools"]]
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": row["query"]}],
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
    )


def json_prompt(tokenizer, row: dict, shots: list[dict] | None = None) -> str:
    return tokenizer.apply_chat_template(
        json_messages(row, shots), add_generation_prompt=True, tokenize=False
    )
