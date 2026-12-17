import json

import pytest

from llmlab.metrics import (
    aggregate,
    bootstrap_ci,
    call_count_bucket,
    is_valid_shape,
    normalize_value,
    parse_json_output,
    parse_tool_call_output,
    score_example,
    strip_code_fence,
)

TOOLS = [
    {
        "name": "search",
        "description": "",
        "parameters": {
            "q": {"type": "str", "description": ""},
            "limit": {"type": "int, optional", "description": "", "default": 10},
            "lang": {"type": "str, optional", "description": "", "default": "en"},
        },
    },
    {"name": "flag", "description": "", "parameters": {"on": {"type": "bool", "description": ""}}},
]


def call(name, **args):
    return {"name": name, "arguments": args}


def score(pred_obj, gold):
    return score_example(pred_obj, gold, TOOLS)


# ---- parsing


def test_strip_code_fence():
    assert strip_code_fence('```json\n[{"a": 1}]\n```') == '[{"a": 1}]'
    assert strip_code_fence("```\n[1]\n```") == "[1]"
    assert strip_code_fence("[1]") == "[1]"


def test_parse_json_output_only_strips_fence():
    assert parse_json_output('```json\n[{"name": "x", "arguments": {}}]\n```') == [
        {"name": "x", "arguments": {}}
    ]
    assert parse_json_output('Here you go: [{"name": "x"}]') is None  # no extraction
    assert parse_json_output("not json") is None


def test_parse_tool_call_output():
    text = (
        '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call>'
    )
    assert parse_tool_call_output(text) == [call("a", x=1), call("b")]
    assert parse_tool_call_output("no calls here") is None
    assert parse_tool_call_output("<tool_call>{bad json}</tool_call>") is None


def test_shape():
    assert is_valid_shape([call("a", x=1)])
    assert is_valid_shape([])
    assert not is_valid_shape({"name": "a", "arguments": {}})
    assert not is_valid_shape([{"name": 1, "arguments": {}}])
    assert not is_valid_shape([{"name": "a", "arguments": []}])
    assert not is_valid_shape([{"name": "a"}])
    assert not is_valid_shape(["a"])


# ---- normalization


def test_bool_is_not_number():
    assert normalize_value(True) != normalize_value(1)
    assert normalize_value(False) != normalize_value(0)
    assert normalize_value(True) == normalize_value(True)
    assert normalize_value(1) == normalize_value(1.0)


def test_numbers_and_strings():
    assert normalize_value(5) == normalize_value(5.0)
    assert normalize_value(0.1) == normalize_value(0.1)
    assert normalize_value(0.1) != normalize_value(0.2)
    assert normalize_value("5") != normalize_value(5)
    assert normalize_value(" New York ") == normalize_value("New York")
    assert normalize_value("New York") != normalize_value("new york")
    assert normalize_value(None) != normalize_value("")
    assert normalize_value(10**30) == normalize_value(10**30)
    assert normalize_value(10**30) != normalize_value(10**30 + 1)  # no float rounding


def test_containers():
    assert normalize_value({"a": 1, "b": 2}) == normalize_value({"b": 2, "a": 1})
    assert normalize_value([1, 2]) != normalize_value([2, 1])
    assert normalize_value([True]) != normalize_value([1])
    assert normalize_value({"x": [1.0, " s"]}) == normalize_value({"x": [1, "s"]})


# ---- scoring


def test_exact_match_ignores_call_and_key_order():
    gold = [call("search", q="a", limit=5), call("flag", on=True)]
    pred = [call("flag", on=True), {"arguments": {"limit": 5.0, "q": "a"}, "name": "search"}]
    s = score(pred, gold)
    assert s == {"json_valid": True, "tool_selection": True, "arg_exact": True,
                 "arg_exact_lenient": True}  # fmt: skip


def test_multiset_counts_duplicates():
    gold = [call("search", q="a"), call("search", q="a")]
    s = score([call("search", q="a")], gold)
    assert not s["tool_selection"] and not s["arg_exact"]


def test_wrong_args_right_tool():
    s = score([call("search", q="b")], [call("search", q="a")])
    assert s["tool_selection"] and not s["arg_exact"]


def test_bool_vs_int_argument_fails():
    s = score([call("flag", on=1)], [call("flag", on=True)])
    assert s["tool_selection"] and not s["arg_exact"] and not s["arg_exact_lenient"]


def test_lenient_explicit_default_equals_omitted():
    gold = [call("search", q="a")]
    pred = [call("search", q="a", limit=10, lang="en")]
    s = score(pred, gold)
    assert not s["arg_exact"] and s["arg_exact_lenient"]
    # and the other direction
    s = score(gold, pred)
    assert not s["arg_exact"] and s["arg_exact_lenient"]


def test_lenient_non_default_value_still_counts():
    s = score([call("search", q="a", limit=20)], [call("search", q="a")])
    assert not s["arg_exact_lenient"]


def test_lenient_null_is_not_omitted():
    s = score([call("search", q="a", limit=None)], [call("search", q="a")])
    assert not s["arg_exact_lenient"]


def test_invalid_prediction_scores_zero():
    for bad in (None, {"name": "x"}, [{"name": "search"}]):
        s = score(bad, [call("search", q="a")])
        assert not any(s.values())


# ---- aggregation


def test_bucket():
    assert [call_count_bucket(n) for n in (1, 2, 3, 7)] == ["1", "2", "3+", "3+"]


def test_bootstrap_ci_bounds():
    r = bootstrap_ci([1.0] * 70 + [0.0] * 30, n_boot=2000, seed=0)
    assert r["n"] == 100 and r["mean"] == pytest.approx(0.7)
    assert r["ci_low"] < 0.7 < r["ci_high"]
    assert bootstrap_ci([1.0] * 10)["ci_low"] == 1.0


def test_aggregate_groups():
    row = {"json_valid": True, "tool_selection": True, "arg_exact": False,
           "arg_exact_lenient": True}  # fmt: skip
    scored = [dict(row, n_gold_calls=n) for n in (1, 1, 2, 4)]
    agg = aggregate(scored, n_boot=100)
    assert agg["all"]["arg_exact"]["n"] == 4
    assert agg["calls_1"]["json_valid"]["n"] == 2
    assert agg["calls_3+"]["tool_selection"]["n"] == 1
    json.dumps(agg)  # serializable


# ---- post-hoc diagnostic


def test_posthoc_wrap_brackets():
    from llmlab.metrics import posthoc_wrap_brackets

    one = '{"name": "a", "arguments": {"x": 1}}'
    assert posthoc_wrap_brackets(one) == ([call("a", x=1)], True)
    two = one + ', {"name": "b", "arguments": {}}'
    assert posthoc_wrap_brackets(two) == ([call("a", x=1), call("b")], True)
    assert posthoc_wrap_brackets("[" + one + "]") == ([call("a", x=1)], False)  # already valid
    assert posthoc_wrap_brackets("```json\n" + one + "\n```") == ([call("a", x=1)], True)
    assert posthoc_wrap_brackets("Sure: " + one) == (None, False)  # no text extraction
    assert posthoc_wrap_brackets("{broken") == (None, False)


def test_main_metric_unchanged_by_posthoc():
    """Bare objects stay invalid in the main metrics; repair exists only in the diagnostic."""
    from llmlab.metrics import parse_output, posthoc_wrap_brackets

    one = '{"name": "search", "arguments": {"q": "a"}}'
    gold1 = [call("search", q="a")]
    gold2 = [call("search", q="a"), call("search", q="a")]
    cases = [(one, gold1), (one + ", " + one, gold2), ("```json\n" + one + "\n```", gold1)]
    for text, gold in cases:
        main = score(parse_output(text, "json"), gold)
        assert not any(main.values()), text  # main metric: invalid
        repaired, flag = posthoc_wrap_brackets(text)
        assert flag and all(score(repaired, gold).values()), text  # diagnostic: repaired
        assert not score(parse_output(text, "json"), gold)["json_valid"]  # still invalid after
