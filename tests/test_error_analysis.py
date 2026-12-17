import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "error_analysis", pathlib.Path(__file__).parents[1] / "scripts" / "error_analysis.py"
)
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)

ROW = {
    "query": "Run f with n=5 for Paris",
    "tools": [
        {
            "name": "f",
            "parameters": {
                "n": {"type": "int", "description": ""},
                "s": {"type": "str", "description": ""},
                "opt": {"type": "int, optional", "description": "", "default": 3},
            },
        },
        {"name": "g", "parameters": {"xs": {"type": "List[int]", "description": ""}}},
    ],
    "answers": [{"name": "f", "arguments": {"n": 5, "s": "Paris"}}],
}


def c(name, **a):
    return {"name": name, "arguments": a}


def primary(pred, row=ROW):
    return ea.classify(pred, row)["primary"]


def test_structural_reasons():
    assert primary(None) == "invalid_output"
    assert primary([c("f", n=5, s="Paris"), c("g", xs=[1])]) == "wrong_call_count"
    assert primary([c("g", xs=[1])]) == "wrong_tool"


def test_value_reasons():
    assert primary([c("f", n=6, s="Paris")]) == "number_value_wrong"
    assert primary([c("f", n=5, s="London")]) == "string_value_wrong"
    assert primary([c("f", n=5, s="paris")]) == "string_case"
    assert primary([c("f", n="5", s="Paris")]) == "type_str_vs_number"
    assert primary([c("f", n=None, s="Paris")]) == "null_vs_value"


def test_optional_and_required():
    assert primary([c("f", n=5, s="Paris", opt=3)]) == "extra_explicit_default"
    assert primary([c("f", n=5, s="Paris", opt=4)]) == "extra_arg_nondefault"
    assert primary([c("f", n=5)]) == "omitted_required"
    assert primary([c("f", n=5, s="Paris", zz=1)]) == "extra_undeclared_arg"
    row = dict(ROW, answers=[c("f", n=5, s="Paris", opt=7)])
    assert primary([c("f", n=5, s="Paris")], row) == "omitted_optional_or_default"


def test_priority_value_beats_default():
    r = ea.classify([c("f", n=6, s="Paris", opt=3)], ROW)
    assert r["primary"] == "number_value_wrong"
    assert r["reasons"] == ["number_value_wrong", "extra_explicit_default"]


def test_list_order_and_alignment():
    row = dict(ROW, answers=[c("g", xs=[1, 2]), c("g", xs=[3])])
    assert primary([c("g", xs=[3]), c("g", xs=[2, 1])], row) == "list_order"


def test_gold_flags_and_type_at_diff():
    row = dict(ROW, answers=[c("f", n=2.5, s="x")])  # gold float for declared int
    assert ea.gold_flags(row) == ["gold_type_mismatch"]
    d = ea.classify([c("f", n=2, s="x")], row)["diffs"][0]
    assert d["gold_type"] == "mismatch" and d["pred_type"] == "ok"
    assert ea.gold_flags(dict(ROW, answers=[c("f", n=1)])) == ["gold_omits_required"]


def test_in_query_and_placeholder():
    assert ea.in_query("Paris", "weather in paris today") is True
    assert ea.in_query(3, "the next 3 days") is True
    assert ea.in_query(3.0, "the next 3 days") is True
    assert ea.in_query("London", "weather in Paris") is False
    assert ea.in_query(True, "anything") is None
    row = dict(ROW, query="Look up n=5 for <x>", answers=[c("f", n=5, s="<some_id>")])
    d = ea.classify([c("f", n=5, s="abc")], row)["diffs"][0]
    assert d["gold_placeholder"] is True and d["gold_in_query"] is False
