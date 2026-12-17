"""Deterministic scoring for Experiment 4 (pre-registered rules).

answer_correct(answer, task):
  * Normalize: NFKC, lowercase, drop thousands separators ("1,450" -> "1450"), split into
    alphanumeric tokens, number words zero..twenty -> digits, digit tokens -> int form
    ("07" -> "7").
  * Refusal = normalized answer starts with the tokens "not found".
  * no_answer task: correct iff the answer is a refusal.
  * Other tasks: correct iff not a refusal, some gold alias occurs as a whole-token sequence
    (so "3" does not match "2013"), and no distractor alias occurs (a same-type value from the
    gold documents, e.g. the old policy's day count, or the losing entity in a comparison).

Citations (answerable tasks only): precision = |cited & gold| / |cited| (0 if nothing cited),
recall = |cited & gold| / |gold|. Unknown doc ids count as wrong citations.
"""

import re
import unicodedata

NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}  # fmt: skip


def norm_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    out = []
    for tok in re.findall(r"[a-z0-9]+", t):
        tok = NUMBER_WORDS.get(tok, tok)
        out.append(str(int(tok)) if tok.isdigit() else tok)
    return out


def contains(hay: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return n > 0 and any(hay[i : i + n] == needle for i in range(len(hay) - n + 1))


def is_refusal(answer: str) -> bool:
    return norm_tokens(answer)[:2] == ["not", "found"]


def answer_correct(answer: str, task: dict) -> bool:
    if task["qtype"] == "no_answer":
        return is_refusal(answer)
    if is_refusal(answer):
        return False
    toks = norm_tokens(answer)
    if not any(contains(toks, norm_tokens(a)) for a in task["answer_aliases"]):
        return False
    return not any(contains(toks, norm_tokens(d)) for d in task["distractors"])


def citation_pr(cited: list[str], gold: list[str]) -> tuple[float, float]:
    c, g = set(cited), set(gold)
    hit = len(c & g)
    return (hit / len(c) if c else 0.0), (hit / len(g) if g else 0.0)
