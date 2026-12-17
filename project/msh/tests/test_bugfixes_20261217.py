"""Regression tests for the 2026-12-17 GPT review fixes.

Covers: Q-estimate denominator, student alias propagation to continuation
workers, repair-to-cluster mapping, optional dev_sel model acceptance, and
``<|im_end|>`` supervision in SFT labels.
"""

from __future__ import annotations

from types import SimpleNamespace

from msh.counterfactual import QEstimate
from msh.pipeline import MSHPipeline, PipelineBackends
from msh.round import ModelUpdate, RoundConfig, RoundState
from msh.trace import Step, Trajectory


def test_timeouts_count_as_failed_continuations():
    est = QEstimate(k=0, n=1, successes=1, errors=3)
    assert est.q == 0.25
    assert QEstimate(k=0, n=0, successes=0, errors=0).q == 0.0


def test_estimate_q_propagates_student_alias(monkeypatch):
    import msh.counterfactual as cf

    seen = {}

    def fake_continue(task_id, prefix, max_steps, seed, temperature, **kwargs):
        seen.update(kwargs)
        return Trajectory(task_id=task_id, harness_id="H0", student="vllm", seed=seed,
                          success=True)

    monkeypatch.setattr(cf, "_continue", fake_continue)
    traj = Trajectory("t", "H0", "vllm", 0,
                      steps=[Step(0, "x", "x=1", "ok")])
    est = cf.estimate_q(traj, 0, Step(0, "x", "x=1", ""), n=1,
                        model_name="theta1")
    assert est.successes == 1
    assert seen["model_name"] == "theta1"


def _diagnosis_with_split_cluster():
    evidence = SimpleNamespace(task_id="t1", category="pagination")
    cluster = SimpleNamespace(evidence=[evidence])
    catalog = SimpleNamespace(clusters={"pagination#2": cluster})
    repair = {"task_id": "t1", "category": "pagination",
              "status": "repaired", "chosen_level": 2}
    return SimpleNamespace(catalog=catalog, repairs=[repair])


def test_internalize_uses_cluster_id_not_category():
    captured = {}

    def train(repairs, routing, theta):
        captured["repairs"] = repairs
        captured["routing"] = routing
        return ModelUpdate(theta_path="theta1", accepted=True)

    be = PipelineBackends(train=train)
    pipeline = MSHPipeline(be, RoundConfig())
    state = RoundState("run")
    state.theta_path = "theta0"
    update = pipeline.update_model(
        state, _diagnosis_with_split_cluster(),
        {"pagination#2": "internalize"}, pipeline.cfg,
    )
    assert update.theta_path == "theta1"
    assert len(captured["repairs"]) == 1
    assert captured["routing"]["pagination#2"] == "internalize"


def test_model_acceptance_gate_rolls_back_negative_gain():
    be = PipelineBackends(
        train=lambda repairs, routing, theta: ModelUpdate(theta_path="theta1", accepted=True),
        accept_model=lambda candidate, base: SimpleNamespace(gain=-0.1, ci=[-0.2, 0.0]),
    )
    pipeline = MSHPipeline(be, RoundConfig(min_accept_gain=0.0))
    state = RoundState("run")
    state.theta_path = "theta0"
    update = pipeline.update_model(
        state, _diagnosis_with_split_cluster(),
        {"pagination#2": "internalize"}, pipeline.cfg,
    )
    assert update.accepted is False
    assert update.theta_path == "theta0"
    assert "acceptance failed" in update.reason


class _CharTokenizer:
    """Tokenize by character so offsets are directly inspectable."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=False):
        parts = []
        for message in messages:
            parts.append(f"<|{message['role']}|>{message['content']}")
            if message["role"] == "assistant":
                parts.append("<|im_end|>")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_sft_labels_include_im_end_and_skip_fewshot_match():
    from scripts.train_sft import SFTDataset

    record = {
        "messages": [
            {"role": "system", "content": "EXAMPLE assistant: hello"},
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "hello"},
        ],
        "assistant_loss": [{"message_index": 2, "mode": "full", "weight": 1.0}],
    }
    item = SFTDataset([record], _CharTokenizer(), max_length=4096)._build(record)
    labels = item["labels"].tolist()
    text = _CharTokenizer().apply_chat_template(record["messages"])
    end = text.rindex("<|im_end|>")
    assert all(labels[i] != -100 for i in range(end, end + len("<|im_end|>")))
    # The assistant content must be matched after the user turn, not at the
    # identical string inside the system few-shot example.
    assert labels[text.index("hello")] == -100
    assert labels[text.rindex("hello")] >= 0


def test_teacher_usage_delta_is_not_cumulative():
    from msh.repair import Repairer

    before = {"calls": 2, "completion_tokens": 100,
              "by_tag": {"locator": {"calls": 2, "prompt_tokens": 50}}}
    after = {"calls": 5, "completion_tokens": 260,
             "by_tag": {"locator": {"calls": 5, "prompt_tokens": 140}}}
    delta = Repairer._usage_delta(after, before)
    assert delta["calls"] == 3
    assert delta["completion_tokens"] == 160
    assert delta["by_tag"]["locator"]["calls"] == 3
    assert delta["by_tag"]["locator"]["prompt_tokens"] == 90
