from llmlab.data import make_split, normalize_query


def _toy(n=100):
    return list(range(n)), {i: f"query number {i}" for i in range(n)}


def test_normalize_query():
    assert normalize_query("  Hello\tWORLD \n") == "hello world"
    assert normalize_query("ｆｕｌｌｗｉｄｔｈ") == "fullwidth"  # NFKC


def test_split_deterministic_and_disjoint():
    ids, q = _toy()
    a = make_split(ids, q, seed=1, n_test=10, n_val=5)
    b = make_split(list(reversed(ids)), q, seed=1, n_test=10, n_val=5)
    assert a["test"] == b["test"] and a["val"] == b["val"] and a["train"] == b["train"]
    s_test, s_val, s_train = set(a["test"]), set(a["val"]), set(a["train"])
    assert len(s_test) == 10 and len(s_val) == 5 and len(s_train) == 85
    assert not (s_test & s_val) and not (s_test & s_train) and not (s_val & s_train)


def test_split_removes_test_duplicates_from_train_and_val():
    ids, q = _toy()
    base = make_split(ids, q, seed=1, n_test=10, n_val=5)
    t0 = base["test"][0]
    v0, tr0 = base["val"][0], base["train"][0]
    q[v0] = q[t0].upper() + "  "  # same after normalization
    q[tr0] = "  " + q[t0]
    s = make_split(ids, q, seed=1, n_test=10, n_val=5)
    assert s["test"] == base["test"]  # test never changes
    assert v0 not in s["val"] and tr0 not in s["train"]
    assert s["counts"]["val_removed_dup_of_test"] == 1
    assert s["counts"]["train_removed_dup_of_test"] == 1
    assert s["removed"] == {"val": [v0], "train": [tr0]}


def test_hub_kernels_disabled_on_import():
    import os

    import llmlab  # noqa: F401

    assert os.environ["USE_HUB_KERNELS"] == "NO"
