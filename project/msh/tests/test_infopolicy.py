"""Leak-policy tests (plan_P0 T6). Uses a real training task; skipped without data."""

import json

import pytest

from msh.config import DATA_ROOT, PROJECT_ROOT

pytestmark = pytest.mark.skipif(not (DATA_ROOT / "data" / "tasks").exists(), reason="AppWorld data missing")


def _train_task():
    return json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())["train"][0]


def test_reference_solution_only_for_train_and_dev_val():
    from msh.infopolicy import reference_solution

    sp = json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())
    for split in ("train", "dev_val"):
        assert "def solution" in reference_solution(sp[split][0])
        assert "Canary String" not in reference_solution(sp[split][0])
    for split in ("dev_sel", "test_normal", "test_challenge"):
        with pytest.raises(PermissionError):
            reference_solution(sp[split][0])


def test_new_concrete_values_are_rejected():
    from msh.infopolicy import audit_help

    t = _train_task()
    ctx = "Task: count my playlists. alice@x.com"
    assert not audit_help(t, "Use the id 48213 for the playlist.", ctx, 3).ok
    assert not audit_help(t, "Log in as 'bob@mail.com'.", ctx, 3).ok
    assert audit_help(t, "You have not checked every page of results yet.", ctx, 2).ok
    assert audit_help(t, "Use alice@x.com as the username.", ctx, 3).ok


def test_paraphrasing_test_assertion_is_rejected():
    from msh.infopolicy import _test_requirements, audit_help

    t = _train_task()
    reqs = _test_requirements(t)
    assert reqs, "expected at least one test requirement string"
    assert not audit_help(t, reqs[0], "", 2).ok


def test_help_never_enters_history():
    from msh.agent import ReactCodeAgent
    from msh.ladder import with_help
    from msh.trace import Step

    init = [{"role": "user", "content": "Task: do X\n\n"}]
    steps = [Step(0, "thought\n```python\nprint(1)\n```", "print(1)", "1", help_level=2, help_text="SECRET HINT")]
    hist = ReactCodeAgent.history(init, steps)
    assert all("SECRET HINT" not in m["content"] for m in hist)
    helped = with_help(hist, "SECRET HINT")
    assert "SECRET HINT" in helped[-1]["content"] and "SECRET HINT" not in hist[-1]["content"]
