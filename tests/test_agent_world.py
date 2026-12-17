import json
from collections import Counter

import pytest

from llmlab.agent_eval import answer_correct, citation_pr, is_refusal, norm_tokens
from llmlab.bm25 import BM25
from llmlab.world import N_DEV, N_TEST, World, make_tasks


def t(answer, aliases, distractors=(), qtype="single_hop"):
    return {"qtype": qtype, "answer": answer, "answer_aliases": list(aliases),
            "distractors": list(distractors)}  # fmt: skip


def test_whole_word_not_substring():
    task = t("3", ["3"])
    assert answer_correct("3", task)
    assert not answer_correct("2013", task)
    assert not answer_correct("13 days", task)


def test_number_words_and_separators():
    assert answer_correct("three days per week", t("3", ["3"]))
    assert answer_correct("about 1,450 credits", t("1450", ["1450"]))
    assert norm_tokens("HR-07") == ["hr", "7"]


def test_distractor_makes_answer_wrong():
    task = t("3", ["3"], ["2"])
    assert answer_correct("3", task)
    assert not answer_correct("3 (previously 2)", task)
    comp = t(
        "Veltrix Dynamics", ["Veltrix Dynamics", "Veltrix", "VTX"], ["Quorra Labs", "Quorra", "QLB"]
    )
    assert answer_correct("VTX", comp)
    assert not answer_correct("Veltrix, not Quorra", comp)


def test_refusal_rules():
    na = t("NOT FOUND", ["NOT FOUND"], qtype="no_answer")
    assert answer_correct("NOT FOUND", na) and answer_correct("not found in the documents", na)
    assert not answer_correct("1200", na)
    assert not answer_correct("NOT FOUND (maybe 3)", t("3", ["3"]))
    assert is_refusal("Not found.") and not is_refusal("It was found in 2010")


def test_citation_pr():
    assert citation_pr(["D1", "D2"], ["D1"]) == (0.5, 1.0)
    assert citation_pr([], ["D1"]) == (0.0, 0.0)


def test_bm25_ranks_exact_doc_first():
    docs = [{"doc_id": "a", "title": "x", "text": "kestrel launch"},
            {"doc_id": "b", "title": "y", "text": "heron launch"}]  # fmt: skip
    assert BM25(docs).search("kestrel", k=5)[0][0] == "a"


@pytest.fixture(scope="module")
def world():
    w = World()
    return w, *make_tasks(w)


def test_deterministic(world):
    w, dev, test = world
    w2 = World()
    dev2, test2 = make_tasks(w2)
    assert [d.text for d in w.docs] == [d.text for d in w2.docs]
    assert json.dumps(test) == json.dumps(test2) and json.dumps(dev) == json.dumps(dev2)


def test_counts_and_disjoint(world):
    _, dev, test = world
    assert Counter(x["qtype"] for x in dev) == Counter(N_DEV)
    assert Counter(x["qtype"] for x in test) == Counter(N_TEST)
    key = lambda x: (x["qtype"], x["template"], x["entity"])  # noqa: E731
    assert not {key(x) for x in dev} & {key(x) for x in test}
    assert len({x["question"] for x in dev + test}) == len(dev + test)


def test_gold_answer_in_gold_docs(world):
    w, dev, test = world
    for x in dev + test:
        if x["qtype"] == "no_answer":
            assert x["gold_docs"] == []
            continue
        text = norm_tokens(" ".join(w.D[d].title + " " + w.D[d].text for d in x["gold_docs"]))
        from llmlab.agent_eval import contains

        assert any(contains(text, norm_tokens(a)) for a in x["answer_aliases"]), x["task_id"]
        assert answer_correct(x["answer"], x), x["task_id"]


def test_comparison_positions_balanced(world):
    _, dev, test = world
    for split in (dev, test):
        pos = Counter(x["answer_position"] for x in split if x["qtype"] == "comparison")
        assert abs(pos["first"] - pos["second"]) <= 1


def test_no_answer_attribute_exists_elsewhere(world):
    _, dev, test = world
    answerable = {x["template"] for x in dev + test if x["qtype"] == "single_hop"}
    for x in dev + test:
        if x["qtype"] == "no_answer":
            assert x["template"] in answerable
