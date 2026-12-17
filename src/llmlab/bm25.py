"""Okapi BM25 over the Experiment 4 corpus. Shared by every system (same parameters)."""

import math
import re
from collections import Counter

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens; no stemming, no stopword list."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs: list[dict], k1: float = K1, b: float = B):
        self.k1, self.b = k1, b
        self.ids = [d["doc_id"] for d in docs]
        self.tf = [Counter(tokenize(d["title"] + " " + d["text"])) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avgdl = sum(self.len) / len(self.len)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[tuple[str, float]]:
        q = tokenize(query)
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
            for w in q:
                if w in tf:
                    s += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm)
            out.append((self.ids[i], s))
        out.sort(key=lambda x: (-x[1], x[0]))  # ties broken by doc id: deterministic
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        return [x for x in self.scores(query)[:k] if x[1] > 0]
