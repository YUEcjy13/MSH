"""SFT dataset construction (no model, no AppWorld)."""

import pytest

from msh.config import MODEL_ROOT

MODEL = MODEL_ROOT / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="Qwen3-0.6B not downloaded")


def _record():
    messages = [
        {"role": "user", "content": "Task: print hello."},
        {"role": "assistant", "content": "thought\n```python\nprint('hello')\n```"},
        {"role": "user", "content": "Output:\n```\nhello\n```\n\n"},
        {"role": "assistant", "content": "done\n```python\ncomplete_task()\n```"},
    ]
    return {
        "task_id": "toy_1",
        "messages": messages,
        "assistant_loss": [
            {"message_index": 1, "mode": "full"},
            {"message_index": 3, "mode": "full"},
        ],
        "meta": {},
        "weight": 1.0,
    }


def test_dataset_masks_user_tokens():
    from transformers import AutoTokenizer

    from scripts.train_sft import SFTDataset

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    ds = SFTDataset([_record()], tok, max_length=2048)
    x = ds[0]
    assert len(x["input_ids"]) == len(x["labels"])
    assert (x["labels"] != -100).sum() > 0
    # The first user message must be masked.
    assert x["labels"][0] == -100


def test_code_only_mode_keeps_some_labels():
    from transformers import AutoTokenizer

    from scripts.train_sft import SFTDataset

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    rec = _record()
    rec["assistant_loss"][0]["mode"] = "code_only"
    x = SFTDataset([rec], tok, max_length=2048)[0]
    assert (x["labels"] != -100).sum() > 0
