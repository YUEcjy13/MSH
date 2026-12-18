"""Deployment-harness component bookkeeping."""

import pytest

from msh.harness import Component, DeploymentHarness, RecoveryHook


def test_add_prune_and_prompt_suffix():
    h = DeploymentHarness()
    h.add(Component("r1", "prompt_rule", "List APIs have pages.", cluster="pagination"))
    h.add(Component("r2", "check_hook", "Check every filter before approving.", cluster="filter"))
    assert "pages" in h.prompt_suffix()
    assert "filter" in h.prompt_suffix()
    assert h.prune("r1")
    assert "pages" not in h.prompt_suffix()
    assert h.get("r1").active is False


def test_without_returns_copy_and_unknown_id():
    h = DeploymentHarness()
    h.add(Component("r1", "prompt_rule", "A"))
    h2 = h.without("r1")
    assert h2.get("r1").active is False
    assert h.get("r1").active is True
    assert h.prune("missing") is False


def test_roundtrip():
    h = DeploymentHarness(harness_id="H1", components=[Component("r1", "prompt_rule", "A")])
    h2 = DeploymentHarness.from_dict(h.to_dict())
    assert h2.harness_id == "H1"
    assert h2.get("r1").text == "A"


def test_bad_kind():
    with pytest.raises(ValueError):
        Component("x", "unknown", "A")


def test_hook_spec_excludes_global_prompt():
    h = DeploymentHarness()
    h.add(Component("global", "prompt_rule", "Always read docs."))
    h.add(Component("auth", "check_hook", "Re-login.", meta={"pattern": r"401", "after": 1}))
    assert "Always read docs." in h.prompt_suffix()
    assert "Re-login." not in h.prompt_suffix()
    # max_fires is part of the spec: dropping it made every state-local
    # component fire without bound inside one episode.
    assert h.hook_spec() == [{"id": "auth", "pattern": r"401", "note": "Re-login.",
                              "after": 1, "max_fires": 0}]


def test_hook_spec_carries_max_fires_and_task_features():
    from msh.harness import Trigger
    h = DeploymentHarness()
    h.add(Component("auth", "check_hook", "Re-login.",
                    meta={"pattern": r"401"},
                    trigger=Trigger(error_pattern=r"401", phase="after_observation",
                                    max_fires=2, task_features={"keyword": "venmo"})))
    # without the instruction a task_features trigger must not fire
    assert h.hook_spec("t_1") == []
    spec = h.hook_spec("t_1", "Pay my venmo roommate")
    assert spec and spec[0]["max_fires"] == 2


def test_recovery_hook_triggers_after_threshold():
    hook = RecoveryHook([{"id": "loop", "pattern": "Execution failed", "note": "Change approach.", "after": 2}])
    assert "Recovery note" not in hook("Execution failed")
    assert "Recovery note" in hook("Execution failed")
    assert "Recovery note" not in hook("Execution successful.")
