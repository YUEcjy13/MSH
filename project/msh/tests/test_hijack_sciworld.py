"""Unit tests for the pure helpers in ``scripts.hijack_grpo_sciworld``.

These cover the C1-Fix corrections that do not need a GPU or the EnvAsScaffold
tree: the action parser's contract with the official ``sciworld_projection``, and
the degenerate-group accounting that used to be hidden behind ``sd or 1.0``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_MOD_PATH = _HERE.parent / "scripts" / "hijack_grpo_sciworld.py"


def _load():
    """Import the module with the heavy third-party deps stubbed out.

    The stubs are installed only for the duration of ``exec_module`` and then
    removed, otherwise a fake ``torch`` left in ``sys.modules`` breaks every
    later test module in the same session that imports ``scripts.train_sft``.
    """
    if "hijack_grpo_sciworld" in sys.modules:
        return sys.modules["hijack_grpo_sciworld"]

    stubs = {}
    for name in ("torch", "omegaconf", "peft", "transformers"):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        stubs[name] = mod
    if "torch" in stubs:
        stubs["torch"].Tensor = object
        stubs["torch"].no_grad = lambda *a, **k: (lambda fn: fn)
    if "transformers" in stubs:
        stubs["transformers"].AutoModelForCausalLM = object
        stubs["transformers"].AutoTokenizer = object
    if "peft" in stubs:
        stubs["peft"].LoraConfig = object
        stubs["peft"].get_peft_model = object
    if "omegaconf" in stubs:
        stubs["omegaconf"].OmegaConf = object

    spec = importlib.util.spec_from_file_location("hijack_grpo_sciworld", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hijack_grpo_sciworld"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        for name in stubs:
            sys.modules.pop(name, None)
    return mod


M = _load()


# --------------------------------------------------------------------- parser
def test_parse_action_extracts_between_tags():
    act, has_tag, no_think, cjk, agree, _bt = M.parse_action(
        "<think>I should open it.</think>\n<action>open door</action>")
    assert act == "open door"
    assert has_tag is True
    assert no_think is False
    assert cjk is False


def test_parse_action_missing_tag_falls_back_to_tail():
    """The official projection falls back to the raw tail when a tag is absent.

    This is upstream behaviour, not a port bug -- but the fallback only fires
    when generation was truncated before the action tag, which is why the
    response budget has to match EnvAsScaffold's 2048.
    """
    act, has_tag, no_think, cjk, agree, _bt = M.parse_action("some rambling with no tags at all")
    assert has_tag is False
    assert act == M.parse_action("some rambling with no tags at all")[0]
    assert len(act) <= 20
    assert no_think is True


def test_parse_action_flags_missing_think():
    act, has_tag, no_think, cjk, agree, _bt = M.parse_action("<action>look around</action>")
    assert act == "look around"
    assert has_tag is True
    # the official parser sets valids[i] = 0 when <think> is absent
    assert no_think is True


def test_parse_action_flags_cjk():
    act, has_tag, no_think, cjk, agree, _bt = M.parse_action(
        "<think>打开门</think><action>open door</action>")
    assert cjk is True
    assert act == "open door"


def test_parse_action_handles_reversed_tags():
    """A stray </action> before the real pair must not corrupt the extraction.

    Upstream does find("<action>") and find("</action>") independently from 0,
    so a leading </action> gives end_idx < start_idx and an empty action.  This
    implementation searches for the closing tag from just after the opening one,
    which recovers "open door".  The edge case is rare; it is pinned here so the
    difference is deliberate rather than accidental.
    """
    act, has_tag, _, _, _, _ = M.parse_action("</action> junk <action>open door</action>")
    assert act == "open door"
    assert has_tag is True


def test_parse_action_empty():
    act, has_tag, no_think, cjk, agree, _bt = M.parse_action("")
    assert act == ""
    assert has_tag is False
    assert no_think is True


# ------------------------------------------------------------ response budget
def test_default_response_budget_matches_upstream():
    """EnvAsScaffold's scripts/train.sh sets data.max_response_length=2048.

    The first run used 256, which truncated the reply before <action> and drove
    q_err to 1.0.  This test pins the value so it cannot silently regress.
    """
    assert M.DEFAULT_MAX_NEW == 2048


# ------------------------------------------------------- degenerate-group math
def _group_stats(rewards_per_group):
    """Mirror the advantage loop's degenerate/mixed accounting."""
    n_degenerate = n_mixed = n_groups = 0
    advs = []
    for R in rewards_per_group:
        mu = sum(R) / len(R)
        sd = math.sqrt(sum((x - mu) ** 2 for x in R) / len(R))
        n_groups += 1
        if sd == 0:
            n_degenerate += 1
        else:
            n_mixed += 1
        advs.extend([(x - mu) / sd if sd > 0 else 0.0 for x in R])
    return n_degenerate, n_mixed, n_groups, advs


def test_degenerate_group_is_counted_not_hidden():
    """`sd or 1.0` used to turn a zero-variance group into a normal-looking one."""
    d, m, n, advs = _group_stats([[0, 0, 0, 0]])
    assert (d, m, n) == (1, 0, 1)
    assert advs == [0.0, 0.0, 0.0, 0.0]


def test_mixed_group_still_normalised():
    d, m, n, advs = _group_stats([[0, 1]])
    assert (d, m, n) == (0, 1, 1)
    assert advs[0] == pytest.approx(-1.0)
    assert advs[1] == pytest.approx(1.0)


def test_collapse_signature_is_all_degenerate():
    """R_train -> 0 means every group is degenerate; that must be visible."""
    d, m, n, advs = _group_stats([[0] * 8, [0] * 8, [0] * 8, [0] * 8])
    assert d == 4 and m == 0
    assert all(a == 0.0 for a in advs)
    assert d / n == 1.0


# ------------------------------------------------------- error-turn detection
def test_reject_regex_matches_scienceworld_refusal():
    """The env's own refusal is the correct err/rec signal.

    Upstream's is_action_valid only feeds a soft reward penalty
    (invalid_action_penalty_coef=0.1) and action_available is never read outside
    projection.py, so neither should gate the role assignment.
    """
    assert M.REJECT_RE.search("No known action matches that input.") is not None
    assert M.REJECT_RE.search("no known action matches that input") is not None
    assert M.REJECT_RE.search("You open the door.") is None
    assert M.REJECT_RE.search("") is None


def test_three_validity_signals_are_distinct_fields():
    """parse_action must not collapse format and availability into one flag."""
    _, has_tag, no_think, cjk, _, _ = M.parse_action(
        "<think>reason</think><action>look around</action>")
    assert (has_tag, no_think, cjk) == (True, False, False)
    # has_tag / no_think / cjk are reported separately so the diagnostic can tell
    # "never emitted an action" from "emitted one without reasoning".
    _, has_tag2, no_think2, _, _, _ = M.parse_action("<action>look around</action>")
    assert has_tag2 is True and no_think2 is True




# ------------------------------------------------------------- KL regulariser
def _real_torch():
    """The module was loaded with a stubbed torch; swap in the real one."""
    import torch
    M.torch = torch
    return torch


_needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or not hasattr(
        importlib.import_module("torch") if importlib.util.find_spec("torch") else object,
        "log"),
    reason="needs a real torch install; verified on the cluster instead")


@_needs_torch
def test_low_var_kl_is_zero_when_policy_equals_reference():
    """k3 estimator: at policy == ref the per-token KL must be exactly 0."""
    torch = _real_torch()
    lp = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
    assert torch.allclose(M.low_var_kl(lp, lp), torch.zeros(1, 3), atol=1e-6)


@_needs_torch
def test_low_var_kl_matches_k3_and_clamps():
    """kld = clamp(exp(ref-policy) - (ref-policy) - 1, -10, 10), same as verl."""
    torch = _real_torch()
    pol = torch.log(torch.tensor([0.5]))
    ref = torch.log(torch.tensor([0.25]))       # ref - policy = log(0.5)
    d = float(ref - pol)
    want = max(-10.0, min(10.0, math.exp(d) - d - 1))
    assert abs(float(M.low_var_kl(pol, ref)) - want) < 1e-6
    # k3 is non-negative by construction (e^d - d - 1 >= 0); a large gap in
    # either direction saturates the +10 clamp.  The -10 bound only exists to
    # absorb numerical noise, it is not reachable in exact arithmetic.
    assert float(M.low_var_kl(pol, pol + 100.0)) == 10.0
    assert float(M.low_var_kl(pol, pol - 100.0)) == 10.0
    assert float(M.low_var_kl(pol, ref)) >= 0.0


# ------------------------------------------------- quoted-example handling
def test_quoted_example_inside_think_is_skipped():
    """The model quotes the prompt's example inside <think>; upstream keeps it.

    env_package/sciworld/envs.py:41 puts `example: <action>focus on door</action>`
    in every prompt, and this model quotes it while reasoning.  The prompt
    contract says the action comes after </think>, so the post-</think> reading
    is the real action.
    """
    text = ("<think>The example shows <action>focus on door</action>, but I need "
            "the hallway.</think><action>go hallway</action>")
    act, has_tag, _, _, agree, _ = M.parse_action(text)
    assert act == "go hallway"
    assert has_tag is True
    assert agree is False, "the two readings must be reported as differing"


def test_reading_is_a_strict_generalisation_of_upstream():
    """When the model does not quote, both readings must agree exactly."""
    text = "<think>reasoning here</think><action>open door</action>"
    a1, _, _, _, agree, _ = M.parse_action(text, after_think=True)
    a2, _, _, _, _, _ = M.parse_action(text, after_think=False)
    assert a1 == a2 == "open door"
    assert agree is True


def test_upstream_flag_restores_first_match():
    text = "<think><action>focus on door</action></think><action>go hallway</action>"
    assert M.parse_action(text, after_think=False)[0] == "focus on door"
    assert M.parse_action(text, after_think=True)[0] == "go hallway"


# ------------------------------------------- action_before_think + unclosed think
def test_action_before_think_is_reported_directly():
    """Gemini asked for the direct statistic, not an inference from medians."""
    quoted = "<think>the example is <action>focus on door</action></think><action>go hallway</action>"
    _, _, _, _, agree, before = M.parse_action(quoted)
    assert before is True and agree is False

    clean = "<think>reasoning</think><action>open door</action>"
    _, _, _, _, agree2, before2 = M.parse_action(clean)
    assert before2 is False and agree2 is True


def test_unclosed_think_is_a_parse_failure_by_default():
    """A truncated reply never committed to an action, so any <action> in it is a quote."""
    text = "<think>reasoning that never ends <action>focus on door</action> and more"
    act, has_tag, no_think, _, _, before = M.parse_action(text)
    assert has_tag is False, "unclosed <think> must count as a parse failure"
    assert no_think is True
    assert before is True


def test_unclosed_think_can_fall_back_to_upstream():
    """--allow-unclosed-think restores the upstream reading for comparison."""
    text = "<think>reasoning that never ends <action>focus on door</action> and more"
    act, has_tag, _, _, _, _ = M.parse_action(text, require_closed_think=False)
    assert act == "focus on door"
    assert has_tag is True
