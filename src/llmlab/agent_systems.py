"""Experiment 4 systems: rule-based, single LLM call, multi-step agent, closed-book control.

All systems share one BM25 index and one tool environment (with optional fault injection).
See docs/exp4_protocol.md for the pre-registered rules this file implements.
"""

import hashlib
import json
import re
import time

from llmlab.bm25 import BM25, tokenize

MAX_STEPS = 10
RETRIES = 2  # non-agent systems: a failed call is retried unchanged up to this many times
SNIPPET_CHARS = 200
FAULT_MSG = "ERROR: service temporarily unavailable"

TOOLS = {
    "search": {"type": "function", "function": {
        "name": "search",
        "description": "Keyword search (BM25) over the document collection. Returns the top 5 "
                       "documents: id, title and the first 200 characters of the text.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    "read": {"type": "function", "function": {
        "name": "read", "description": "Return the full text of one document.",
        "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}},
                       "required": ["doc_id"]}}},
    "answer": {"type": "function", "function": {
        "name": "answer",
        "description": "Give the final answer and the ids of the documents that support it.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "A short answer: just the value or name."},
            "citations": {"type": "array", "items": {"type": "string"}}},
            "required": ["answer", "citations"]}}},
}  # fmt: skip

ANSWER_RULES = (
    "Call the answer tool with a short answer: only the value or name asked for, no sentence. "
    "Name people by their full name (first and last name). "
    'If the answer is not in the documents, call answer with answer "NOT FOUND" and an empty '
    "citations list. Always finish by calling the answer tool; never reply with plain text."
)
AGENT_PROMPT = (
    "You are a research assistant. Answer the user's question using only the document "
    "collection, which you can access through tools. Use search to find documents and read to "
    "see a document's full text. Some questions need several steps, for example finding which "
    "company makes a product and then looking up that company. Companies are often referred to "
    "by a short name or an abbreviation; a company's profile document says which names it goes "
    "by. Tools can occasionally fail with an error; if that happens you may try again. "
    "Do not repeat a search you have already made; if the results do not help, read the most "
    "promising documents or search with different keywords. "
    + ANSWER_RULES
    + " Cite the ids of the documents that contain the facts you used."
)
SINGLE_PROMPT = (
    "You are a research assistant. Answer the user's question using only the documents given "
    "in the message. " + ANSWER_RULES + " Cite the ids of the documents that contain the facts "
    "you used."
)
CLOSED_PROMPT = (
    "Answer the user's question from your own knowledge. " + ANSWER_RULES.replace(
        "in the documents", "known to you") + " Use an empty citations list."
)  # fmt: skip


class Env:
    """search/read with deterministic fault injection; records every call."""

    def __init__(self, corpus, bm25: BM25, system, task_id, fault_rate=0.0, seed=0):
        self.docs = {d["doc_id"]: d for d in corpus}
        self.bm25, self.system, self.task_id = bm25, system, task_id
        self.fault_rate, self.seed = fault_rate, seed
        self.calls: list[dict] = []

    def _fails(self) -> bool:
        if self.fault_rate <= 0:
            return False
        key = f"{self.seed}|{self.system}|{self.task_id}|{len(self.calls)}"
        h = int(hashlib.sha256(key.encode()).hexdigest()[:15], 16) / 16**15
        return h < self.fault_rate

    def call(self, name: str, args: dict) -> str:
        failed = self._fails()
        rec = {"tool": name, "args": args, "injected_failure": failed}
        self.calls.append(rec)
        rec["result"] = FAULT_MSG if failed else self._run(name, args)
        return rec["result"]

    def _run(self, name: str, args: dict) -> str:
        if name == "search":
            hits = self.bm25.search(str(args.get("query", "")), k=5)
            if not hits:
                return "No documents found."
            return "\n".join(
                f"[{d}] {self.docs[d]['title']} | {self.docs[d]['text'][:SNIPPET_CHARS]}"
                for d, _ in hits
            )
        if name == "read":
            d = self.docs.get(str(args.get("doc_id", "")).strip().strip("[]"))
            return (
                f"[{d['doc_id']}] {d['title']}\n{d['text']}" if d else "ERROR: no such document id"
            )
        return f"ERROR: unknown tool {name}"

    def call_retry(self, name: str, args: dict) -> str:
        for _ in range(RETRIES + 1):
            out = self.call(name, args)
            if out != FAULT_MSG:
                return out
        return out

    @property
    def n_injected(self) -> int:
        return sum(c["injected_failure"] for c in self.calls)


# ------------------------------------------------------------------ rule-based system
STOP = set("the a an of in is was what which who how many much does do did when where per at "
           "to for and or by its their it company".split())  # fmt: skip
YEAR = r"\b(?:19|20)\d{2}\b"
NUMBER = r"\b\d{1,3}(?:,\d{3})+\b|(?<![\d,])\b\d{3}\b(?![\d,])"
COUNT = r"\b([1-9]|one|two|three|four|five|six|seven|eight|nine)\s+days?\b"
CITY = r"\b(?:in|from)\s+((?:New |Port )?[A-Z][a-z]+(?: Bay| Falls)?)\b"
NAME2 = r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b"
CAPWORD = r"\b([A-Z][A-Za-z]+(?: [A-Z][a-z]+)?)\b"
SENT_START = {"The", "It", "Its", "Before", "Under", "From", "Since", "Inside", "Engineers",
              "Shipments", "Buyers", "Staff", "Most", "Leadership", "Company", "About"}  # fmt: skip
MONTHS = set("January February March April May June July August September October November "
             "December".split())  # fmt: skip
WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
COMPARISON = re.compile(
    r"^Which (was founded earlier|was launched first|costs less|has more employees|"
    r"company allows more remote-work days per week), (?:the )?(.+?) or (?:the )?(.+?)\?$"
)
COMP_RULE = {"was founded earlier": ("year", min), "was launched first": ("year", min),
             "costs less": ("number", min), "has more employees": ("number", max),
             "company allows more remote-work days per week": ("count", max)}  # fmt: skip


def question_type(q: str) -> str | None:
    if re.search(r"^When was .* founded\?|^In what year", q):
        return "year"
    if "cost, in credits" in q or q.startswith("How many people work at"):
        return "number"
    if q.startswith("How many days per week"):
        return "count"
    if q.startswith("Where is") or "In which city" in q:
        return "city"
    if q.startswith("Who is"):
        return "person"
    if q.startswith("Which company"):
        return "company"
    return None


def extract(sentence: str, vtype: str, exclude: set[str]) -> str | None:
    """First value of the given type in the sentence (words in the question are excluded)."""
    if vtype == "year":
        m = re.findall(YEAR, sentence)
        return m[0] if m else None
    if vtype == "number":
        m = re.findall(NUMBER, sentence)
        return m[0].replace(",", "") if m else None
    if vtype == "count":
        m = re.findall(COUNT, sentence)
        return str(WORDNUM.get(m[0], m[0])) if m else None
    pat = {"city": CITY, "person": NAME2, "company": CAPWORD}[vtype]
    for c in re.findall(pat, sentence):
        words = set(c.lower().split())
        if words & exclude or c.split()[0] in SENT_START | MONTHS:
            continue
        return c
    return None


def best_value(env: Env, text: str, vtype: str, query: str) -> str | None:
    qtok = set(tokenize(query)) - STOP
    sents = re.split(r"(?<=[.:;])\s+", text)
    ranked = sorted(range(len(sents)), key=lambda i: -len(qtok & set(tokenize(sents[i]))))
    for i in ranked:
        v = extract(sents[i], vtype, qtok)
        if v:
            return v
    return None


def lookup(env: Env, query: str, vtype: str, min_score: float) -> tuple[str | None, str | None]:
    out = env.call_retry("search", {"query": query})
    if out == FAULT_MSG or out.startswith("No documents"):
        return None, None
    top = re.match(r"\[(D\d+)\]", out).group(1)
    if env.bm25.search(query, k=1)[0][1] < min_score:
        return None, None
    text = env.call_retry("read", {"doc_id": top})
    if text == FAULT_MSG:
        return None, None
    return best_value(env, text.split("\n", 1)[1], vtype, query), top


def rule_system(task: dict, env: Env, min_score: float = 0.0) -> dict:
    q = task["question"]
    m = COMPARISON.match(q)
    if m:
        vtype, pick = COMP_RULE[m.group(1)]
        vals, cites = {}, []
        for ent in (m.group(2), m.group(3)):
            v, d = lookup(env, ent, vtype, min_score)
            if v is None:
                return {"answer": "NOT FOUND", "citations": []}
            vals[ent], cites = int(v), cites + [d]
        if vals[m.group(2)] == vals[m.group(3)]:
            return {"answer": "NOT FOUND", "citations": []}
        return {"answer": pick(vals, key=vals.get), "citations": cites}
    vtype = question_type(q)
    v, d = lookup(env, q, vtype, min_score) if vtype else (None, None)
    return {"answer": v, "citations": [d]} if v else {"answer": "NOT FOUND", "citations": []}


# ------------------------------------------------------------------ LLM systems
def parse_tool_calls(msg: dict) -> tuple[list[dict], list[str]]:
    """Well-formed tool calls and parse errors from one assistant message."""
    calls, errors = [], []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments are not an object")
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
        except (json.JSONDecodeError, ValueError) as e:
            errors.append(f"{fn.get('name')}: {e}")
    return calls, errors


def final_answer(call: dict) -> dict | None:
    a = call["args"]
    if call["name"] != "answer" or not isinstance(a.get("answer"), (str, int, float)):
        return None
    cites = a.get("citations") or []
    cites = [str(c).strip().strip("[]") for c in cites] if isinstance(cites, list) else []
    return {"answer": str(a["answer"]), "citations": cites}


class Chat:
    def __init__(self, client, url: str, model: str):
        self.client, self.url, self.model = client, url, model
        self.turns, self.prompt_tokens, self.completion_tokens = [], 0, 0

    async def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": 0.0, "top_p": 1.0, "max_tokens": 512, "seed": 0}  # fmt: skip
        r = await self.client.post(self.url, json=body, timeout=300)
        r.raise_for_status()
        js = r.json()
        self.prompt_tokens += js["usage"]["prompt_tokens"]
        self.completion_tokens += js["usage"]["completion_tokens"]
        msg = js["choices"][0]["message"]
        self.turns.append({"content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
                           "finish_reason": js["choices"][0]["finish_reason"]})  # fmt: skip
        return msg


async def one_shot(chat: Chat, system: str, user: str) -> tuple[dict | None, dict]:
    msg = await chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                     [TOOLS["answer"]])  # fmt: skip
    calls, errors = parse_tool_calls(msg)
    info = {"model_turns": 1, "turns_with_tool_call": int(bool(calls)), "parse_errors": errors}
    for c in calls:
        fa = final_answer(c)
        if fa:
            return fa, info
    return None, info


async def single_call(task: dict, env: Env, chat: Chat):
    out = env.call_retry("search", {"query": task["question"]})
    ids = re.findall(r"^\[(D\d+)\]", out, flags=re.M) if out != FAULT_MSG else []
    texts = [t for t in (env.call_retry("read", {"doc_id": d}) for d in ids) if t != FAULT_MSG]
    user = "Documents:\n\n" + "\n\n".join(texts) if texts else "Documents: (none retrieved)"
    return await one_shot(chat, SINGLE_PROMPT, f"{user}\n\nQuestion: {task['question']}")


async def closed_book(task: dict, env: Env, chat: Chat):
    return await one_shot(chat, CLOSED_PROMPT, task["question"])


async def agent(task: dict, env: Env, chat: Chat, max_steps: int = MAX_STEPS):
    messages = [{"role": "system", "content": AGENT_PROMPT},
                {"role": "user", "content": task["question"]}]  # fmt: skip
    info = {"model_turns": 0, "turns_with_tool_call": 0, "parse_errors": [], "end": None}
    for step in range(1, max_steps + 1):
        tools = list(TOOLS.values()) if step < max_steps else [TOOLS["answer"]]
        msg = await chat(messages, tools)
        info["model_turns"] += 1
        calls, errors = parse_tool_calls(msg)
        info["parse_errors"] += errors
        info["turns_with_tool_call"] += int(bool(calls))
        turn = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            turn["tool_calls"] = msg["tool_calls"]
        messages.append(turn)
        if not calls and not errors:
            info["end"] = "no_tool_call"
            return None, info
        for c in calls:
            fa = final_answer(c)
            if fa:
                info["end"] = "answer"
                return fa, info
        if step == max_steps:  # only answer was offered; other tool calls are not executed
            break
        for tc in msg.get("tool_calls") or []:
            c = next((x for x in calls if x["id"] == tc.get("id")), None)
            if c is None:
                result = "ERROR: could not parse the tool call arguments as JSON"
            elif c["name"] in ("search", "read"):
                result = env.call(c["name"], c["args"])
            else:
                result = "ERROR: invalid answer call; it needs 'answer' (string) and 'citations'"
            messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": result})
    info["end"] = "out_of_steps"
    return None, info


# ------------------------------------------------------------------ Agent-B
# Agent-A (`agent` above) is frozen as the naive agent. Agent-B changes only the prompt and two
# loop rules; there is no automatic retry in code, so error recovery is the model's own.
AGENT_B_PROMPT = (
    "You are a research assistant. Answer the user's question using only the document "
    "collection, which you can access through tools.\n"
    "How to work:\n"
    "- search shows only the first 200 characters of each document, and the fact you need is "
    "often further down. Before answering, read the documents that look relevant.\n"
    "- Some questions need several steps, for example finding which company makes a product and "
    "then looking up that company. Companies are often referred to by a short name or an "
    "abbreviation; a company's profile document says which names it goes by.\n"
    "- If a tool returns an ERROR, call it again or try different keywords. An error does not "
    "mean that the information is missing.\n"
    "- Do not repeat a search that succeeded; use different keywords or read documents instead.\n"
    "- Answer NOT FOUND only after you have successfully searched and read documents and the "
    "answer is not in them.\n"
    "- Cite only documents you have read and that contain the facts you used.\n"
    "A typical sequence: search, then read the one or two most relevant results, then (if the "
    "question needs another step) search for the next entity and read again, then answer.\n"
    + ANSWER_RULES
)


def not_found_guard(env: Env) -> str:
    """Rejection message for an early NOT FOUND; names a document to read when there is one."""
    msg = (
        "ERROR: you may answer NOT FOUND only after at least one successful search and one "
        "successful read."
    )
    hits = [c for c in env.calls if c["tool"] == "search" and c["result"].startswith("[D")]
    if hits:
        doc = hits[-1]["result"][1:5]
        return msg + f' Call read on a relevant search result, for example read("{doc}").'
    return msg + " Call search first."


def succeeded(env: Env, tool: str) -> bool:
    return any(
        c["tool"] == tool
        and not c["injected_failure"]
        and not c["result"].startswith(("ERROR", "No documents"))
        for c in env.calls
    )


async def agent_b(task: dict, env: Env, chat: Chat, max_steps: int = MAX_STEPS):
    messages = [{"role": "system", "content": AGENT_B_PROMPT},
                {"role": "user", "content": task["question"]}]  # fmt: skip
    info = {"model_turns": 0, "turns_with_tool_call": 0, "parse_errors": [], "end": None,
            "guard_blocks": 0}  # fmt: skip
    for step in range(1, max_steps + 1):
        last = step == max_steps
        tools = list(TOOLS.values()) if not last else [TOOLS["answer"]]
        msg = await chat(messages, tools)
        info["model_turns"] += 1
        calls, errors = parse_tool_calls(msg)
        info["parse_errors"] += errors
        info["turns_with_tool_call"] += int(bool(calls))
        turn = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            turn["tool_calls"] = msg["tool_calls"]
        messages.append(turn)
        if not calls and not errors:
            info["end"] = "no_tool_call"
            return None, info
        results = {}
        for c in calls:
            fa = final_answer(c)
            if not fa:
                continue
            refusal = fa["answer"].strip().upper().startswith("NOT FOUND")
            # Guard: before the last step, NOT FOUND needs a successful search and read.
            if refusal and not last and not (succeeded(env, "search") and succeeded(env, "read")):
                info["guard_blocks"] += 1
                results[c["id"]] = not_found_guard(env)
                continue
            info["end"] = "answer"
            return fa, info
        if last:  # only answer was offered; other tool calls are not executed
            break
        for tc in msg.get("tool_calls") or []:
            c = next((x for x in calls if x["id"] == tc.get("id")), None)
            if c is None:
                result = "ERROR: could not parse the tool call arguments as JSON"
            elif c["id"] in results:
                result = results[c["id"]]
            elif c["name"] in ("search", "read"):
                result = env.call(c["name"], c["args"])
            else:
                result = "ERROR: invalid answer call; it needs 'answer' (string) and 'citations'"
            messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": result})
    info["end"] = "out_of_steps"
    return None, info


async def run_task(system: str, task: dict, env: Env, chat: Chat | None, min_score: float):
    t0 = time.perf_counter()
    if system == "rule":
        res, info = rule_system(task, env, min_score), {"model_turns": 0}
    else:
        fn = {"single": single_call, "closed": closed_book, "agent": agent, "agent_b": agent_b}[
            system
        ]
        res, info = await fn(task, env, chat)
    return res, info, time.perf_counter() - t0
