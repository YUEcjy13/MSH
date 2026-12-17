import math

import torch

from msh.splice import to_sft_record
from msh.trace import Step, Trajectory
from scripts.train_sft import _truncate_head_tail, weighted_causal_lm_loss


def test_weighted_loss_matches_plain_ce_when_uniform():
    torch.manual_seed(0)
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]])
    labels = torch.tensor([[-100, 0, 1]])
    ones = torch.ones_like(labels, dtype=torch.float)
    plain = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 2), labels[:, 1:].reshape(-1), ignore_index=-100
    )
    assert torch.allclose(weighted_causal_lm_loss(logits, labels, ones), plain, atol=1e-6)


def test_weighted_loss_selects_only_weighted_token():
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]])
    labels = torch.tensor([[-100, 0, 1]])
    w = torch.tensor([[0.0, 1.0, 0.0]])
    # shifted targets are [0, 1]; only the first target (logit row 0) has weight.
    expected = -torch.log_softmax(logits[0, 0], dim=-1)[0] / 2.0
    assert torch.allclose(weighted_causal_lm_loss(logits, labels, w), expected, atol=1e-6)


def test_truncate_keeps_weights_aligned():
    ids = list(range(20))
    labels = [-100] * 20
    weights = [float(i) for i in range(20)]
    out_ids, out_labels, out_w = _truncate_head_tail(ids, labels, 10, weights)
    assert out_ids == [0, 1, 2] + list(range(13, 20))
    assert out_w == [0.0, 1.0, 2.0] + [float(i) for i in range(13, 20)]


def test_repair_step_gets_weight():
    steps = [
        Step(index=0, assistant="a0", code="x=0", output="o0"),
        Step(index=1, assistant="a1", code="x=1", output="o1"),
    ]
    traj = Trajectory(task_id="t_1", harness_id="h", student="s", seed=1, steps=steps,
                      meta={"msh_k_star": 1, "msh_kappa_per_token": 0.1})
    rec = to_sft_record(traj, [{"role": "user", "content": "hi"}], tw=0.05)
    # initial user is message 0; step 0 assistant is 1; step 1 assistant is 3.
    by_idx = {x["message_index"]: x for x in rec["assistant_loss"]}
    assert "weight" not in by_idx[1]
    assert math.isclose(by_idx[3]["weight"], math.exp(-2.0), rel_tol=1e-6)


def test_warm_start_record_has_no_weights():
    steps = [Step(index=0, assistant="a0", code="x=0", output="o0")]
    traj = Trajectory(task_id="t_1", harness_id="h", student="s", seed=1, steps=steps, meta={})
    rec = to_sft_record(traj, [{"role": "user", "content": "hi"}])
    assert all("weight" not in x for x in rec["assistant_loss"])


def test_weight_scales_loss_with_token_denominator():
    torch.manual_seed(0)
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]])
    labels = torch.tensor([[-100, 0, 1]])
    w1 = torch.tensor([[0.0, 0.5, 0.5]])
    w2 = torch.tensor([[0.0, 1.0, 1.0]])
    l1 = weighted_causal_lm_loss(logits, labels, w1)
    l2 = weighted_causal_lm_loss(logits, labels, w2)
    assert torch.allclose(l2, 2 * l1, atol=1e-6)
