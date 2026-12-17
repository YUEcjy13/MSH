"""Round-trip check: teacher-forced log-prob equals the log-prob observed during generation.

Uses the local Qwen3-0.6B on CPU; skipped if the weights are not present.
"""

import os

import pytest

from msh.config import MODEL_ROOT

MODEL = MODEL_ROOT / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="Qwen3-0.6B not downloaded")


def test_teacher_forced_logprob_matches_generation():
    import torch

    from msh.kappa import ActionScorer

    sc = ActionScorer(str(MODEL))
    messages = [{"role": "user", "content": "Write one line of Python that prints hello."}]
    prefix = sc._prefix_ids(messages)
    ids = torch.tensor([prefix])
    with torch.no_grad():
        out = sc.model.generate(ids, max_new_tokens=12, do_sample=False, output_scores=True, return_dict_in_generate=True)
    new = out.sequences[0, len(prefix):]
    gen_lp = sum(
        float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(out.scores, new)
    )
    text = sc.tok.decode(new, skip_special_tokens=False)
    tf_lp, n = sc.logprob(messages, text)
    assert n == len(new), "tokenization round trip changed the token count"
    assert tf_lp == pytest.approx(gen_lp, abs=1e-2)


def test_help_changes_logprob():
    from msh.kappa import ActionScorer

    sc = ActionScorer(str(MODEL))
    base = [{"role": "user", "content": "Approve this month's requests from my roommates."}]
    helped = [{"role": "user", "content": base[0]["content"] + "\nHint: the instruction has two filters."}]
    action = "roommates = get_roommates()"
    lp0, _ = sc.logprob(base, action)
    lp1, _ = sc.logprob(helped, action)
    assert lp0 != lp1
