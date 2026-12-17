"""VLLMScorer request/parse path without a live server."""

import math

import pytest

from msh.config import MODEL_ROOT

MODEL = MODEL_ROOT / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="Qwen3-0.6B not downloaded")


def test_logprob_sums_action_positions(monkeypatch):
    from msh.kappa import VLLMScorer

    sc = VLLMScorer(tokenizer_path=str(MODEL), base_url="http://127.0.0.1:1/v1")
    messages = [{"role": "user", "content": "Say hello."}]
    action = "print('hello')"
    prefix = sc._prefix_ids(messages)
    act = sc.tok(action, add_special_tokens=False)["input_ids"]

    def fake_request(ids, prompt_logprobs):
        assert ids[: len(prefix)] == prefix
        return {"prompt_logprobs": [{str(t): {"logprob": -0.5}} for t in ids]}

    monkeypatch.setattr(sc, "_request", fake_request)
    lp, n = sc.logprob(messages, action)
    sc.close()
    assert n == len(act)
    assert math.isfinite(lp)
