import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "train_lora", pathlib.Path(__file__).parents[1] / "scripts" / "train_lora.py"
)
tl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tl)


def test_make_batches_deterministic_and_complete():
    lengths = [i % 37 for i in range(1000)]
    a = tl.make_batches(lengths, 16, seed=3)
    b = tl.make_batches(lengths, 16, seed=3)
    assert a == b
    flat = sorted(i for batch in a for i in batch)
    assert flat == list(range(1000))
    assert tl.make_batches(lengths, 16, seed=4) != a


def test_collate_pads_and_masks():
    ex = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}]
    b = tl.collate(ex, pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_lr_schedule():
    assert tl.lr_at(0, 100, 10, 1.0) == 0.1
    assert tl.lr_at(9, 100, 10, 1.0) == 1.0
    assert abs(tl.lr_at(100, 100, 10, 1.0)) < 1e-9


def test_target_loss_matches_hf_loss():
    import os

    import pytest
    import torch

    if not torch.cuda.is_available() or not os.path.isdir(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct")
    ):
        pytest.skip("needs GPU and cached model")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmlab.sft import build_example
    from tests.test_sft import ROW

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda()
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    model.eval()
    ex1 = build_example(tok, ROW)
    ex2 = build_example(tok, dict(ROW, query="Only the LCM of 12 and 15."))
    batch = {k: v.cuda() for k, v in tl.collate([ex1, ex2], tok.pad_token_id).items()}
    with torch.no_grad():
        ours, n = tl.target_loss(model, batch)
        ref = model(**batch).loss
    assert n == ex1["n_target"] + ex2["n_target"]  # shift drops position 0, a prompt token
    assert torch.allclose(ours, ref, rtol=1e-4), (ours.item(), ref.item())
