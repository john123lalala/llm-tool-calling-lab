import asyncio
import json

from llmlab import agent_systems as S
from llmlab.bm25 import BM25

CORPUS = [
    {"doc_id": "D001", "title": "About Veltrix Dynamics",
     "text": "Veltrix Dynamics, often shortened to VTX, is an optics firm. The company was set up "
             "in 2009. Its head office is in Port Amsel. It employs about 1,200 people."},
    {"doc_id": "D002", "title": "VTX names new CEO",
     "text": "VTX has appointed Mara Ilsen as its chief executive. Ilsen joins from QLB."},
    {"doc_id": "D003", "title": "Memo: HR-12",
     "text": "Under HR-12, which took effect in March 2022, VTX staff may work off-site up to "
             "three days per week. It replaces HR-07, which allowed 2 days."},
    {"doc_id": "D004", "title": "About Quorra Labs",
     "text": "Quorra Labs, known as QLB, works in robotics. It has been operating since 2013."},
]  # fmt: skip
BM = BM25(CORPUS)


def env(task_id="t1", rate=0.0, system="agent"):
    return S.Env(CORPUS, BM, system, task_id, rate, seed=0)


# ---------------------------------------------------------------- fault injection
def failure_pattern(e, n=200):
    return [e.call("search", {"query": "VTX"}) == S.FAULT_MSG for _ in range(n)]


def test_faults_deterministic_and_keyed():
    a, b = failure_pattern(env(rate=0.2)), failure_pattern(env(rate=0.2))
    assert a == b
    assert failure_pattern(env("t2", 0.2)) != a
    assert failure_pattern(env(rate=0.2, system="single")) != a


def test_fault_rate_close_to_nominal_and_zero_means_never():
    pattern = failure_pattern(env(rate=0.2), n=4000)
    assert 0.17 < sum(pattern) / len(pattern) < 0.23
    assert not any(failure_pattern(env(rate=0.0)))


def test_retry_policy_bounded():
    e = env(rate=1.0)
    assert e.call_retry("search", {"query": "VTX"}) == S.FAULT_MSG
    assert len(e.calls) == S.RETRIES + 1


# ---------------------------------------------------------------- rule extraction
def test_question_types():
    assert S.question_type("When was Veltrix Dynamics founded?") == "year"
    assert S.question_type("How much does the Orrin X2 cost, in credits?") == "number"
    assert S.question_type("How many days per week can VTX employees work remotely?") == "count"
    assert S.question_type("Where is Veltrix Dynamics headquartered?") == "city"
    assert S.question_type("Who is the chief executive of VTX?") == "person"
    assert S.question_type("Which company makes the Orrin X2?") == "company"


def test_extract_values():
    assert S.extract("The company was set up in 2009.", "year", set()) == "2009"
    assert S.extract("It employs about 1,200 people.", "number", set()) == "1200"
    assert S.extract("It employs about 2009 people.", "number", set()) is None  # a year
    assert S.extract("staff may work up to three days per week.", "count", set()) == "3"
    assert S.extract("Its head office is in Port Amsel.", "city", set()) == "Port Amsel"
    assert S.extract("VTX has appointed Mara Ilsen as CEO.", "person", {"vtx"}) == "Mara Ilsen"


def test_rule_system_single_hop_and_comparison():
    task = {"task_id": "t", "question": "How many days per week can VTX employees work remotely?"}
    assert S.rule_system(task, env())["answer"] == "3"  # the current policy, not the old 2
    q = "Which was founded earlier, Veltrix Dynamics or Quorra Labs?"
    out = S.rule_system({"task_id": "t", "question": q}, env())
    assert out["answer"] == "Veltrix Dynamics" and set(out["citations"]) == {"D001", "D004"}


# ---------------------------------------------------------------- agent loop
class FakeChat:
    def __init__(self, replies):
        self.replies, self.offered, self.turns = list(replies), [], []

    async def __call__(self, messages, tools):
        self.offered.append([t["function"]["name"] for t in tools])
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def call(name, args, i=0):
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": fn}]}


def test_last_step_executes_only_answer():
    for agent in (S.agent, S.agent_b):
        e, chat = env(), FakeChat([call("search", {"query": "VTX"})])
        res, info = asyncio.run(agent({"question": "q"}, e, chat, max_steps=3))
        assert res is None and info["end"] == "out_of_steps"
        assert chat.offered[-1] == ["answer"] and len(e.calls) == 2  # step 3 not executed


def test_plain_text_ending_is_a_failure():
    text = {"content": "NOT FOUND []", "tool_calls": None}
    for agent in (S.agent, S.agent_b):
        res, info = asyncio.run(agent({"question": "q"}, env(), FakeChat([text])))
        assert res is None and info["end"] == "no_tool_call"
    res, info = asyncio.run(S.closed_book({"question": "q"}, env(), FakeChat([text])))
    assert res is None and info["turns_with_tool_call"] == 0


def test_agent_b_guard_blocks_early_not_found():
    nf = call("answer", {"answer": "NOT FOUND", "citations": []})
    chat = FakeChat([nf, call("search", {"query": "VTX"}, 1), nf,
                     call("read", {"doc_id": "D001"}, 2), nf])  # fmt: skip
    e = env()
    res, info = asyncio.run(S.agent_b({"question": "q"}, e, chat))
    assert info["guard_blocks"] == 2 and res["answer"] == "NOT FOUND"
    assert [c["tool"] for c in e.calls] == ["search", "read"]
    assert 'read("D00' in S.not_found_guard(e) or "successful" in S.not_found_guard(e)
