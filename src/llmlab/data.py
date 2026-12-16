"""Dataset loading, query normalization and the deterministic train/val/test split."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from typing import Any

DATASET_ID = "Salesforce/xlam-function-calling-60k"

_WS = re.compile(r"\s+")


def normalize_query(q: str) -> str:
    """Normalization used for exact duplicate detection: NFKC, casefold, collapse whitespace."""
    q = unicodedata.normalize("NFKC", q).casefold()
    return _WS.sub(" ", q).strip()


def make_split(
    ids: list[int],
    queries: dict[int, str],
    seed: int = 42,
    n_test: int = 1000,
    n_val: int = 500,
) -> dict[str, Any]:
    """Shuffle ids with a fixed seed, cut test/val/train, then drop train/val examples whose
    normalized query exactly matches a test query. The test split itself is never altered."""
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    test = order[:n_test]
    val = order[n_test : n_test + n_val]
    train = order[n_test + n_val :]

    test_q = {normalize_query(queries[i]) for i in test}
    val_removed = [i for i in val if normalize_query(queries[i]) in test_q]
    train_removed = [i for i in train if normalize_query(queries[i]) in test_q]
    val_removed_set, train_removed_set = set(val_removed), set(train_removed)
    val = [i for i in val if i not in val_removed_set]
    train = [i for i in train if i not in train_removed_set]

    val_q = {normalize_query(queries[i]) for i in val}
    train_val_dupes = sum(normalize_query(queries[i]) in val_q for i in train)

    return {
        "seed": seed,
        "dataset": DATASET_ID,
        "query_normalization": "NFKC + casefold + collapse whitespace + strip",
        "counts": {
            "test": len(test),
            "val": len(val),
            "train": len(train),
            "val_removed_dup_of_test": len(val_removed),
            "train_removed_dup_of_test": len(train_removed),
            "train_dup_of_val_not_removed": train_val_dupes,
        },
        "removed": {"val": sorted(val_removed), "train": sorted(train_removed)},
        "test": test,
        "val": val,
        "train": train,
    }


def load_rows() -> dict[int, dict[str, Any]]:
    """Load xLAM and return {id: row} with tools/answers parsed from JSON strings."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID)["train"]
    rows = {}
    for r in ds:
        rows[r["id"]] = {
            "id": r["id"],
            "query": r["query"],
            "tools": json.loads(r["tools"]),
            "answers": json.loads(r["answers"]),
        }
    return rows


def load_splits(path: str = "data_splits/splits.json") -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)
