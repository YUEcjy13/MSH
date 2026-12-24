"""Protocol-level unit tests (2026-12-18): statistics, arms, panel, routing.

These cover the pieces the formal protocol depends on and that are pure CPU:
cluster bootstrap, power/MDE, the 2x2 interaction report, arm construction from
a shared ladder run, deterministic panel selection and the routing changes.
"""

from __future__ import annotations

import math

import pytest

from msh.arms import (ARMS, clean_levels, pad_to_budget, select_arm_states,
                      supervised_chars)
from msh.evaluation import (infra_error_count, per_task_success, two_by_two_report)
from msh.panel import stratified_panel, task_meta
from msh.power import (decompose_variance, design_table, mde_from_se, noise_report,
                       paired_se_binary, required_repeats, required_tasks)
from msh.profile import HelpProfile, deployable_d1, deployable_d1_ratio
from msh.search import bootstrap_report, paired_bootstrap_ci


# --------------------------------------------------------------- bootstrap
def test_cluster_bootstrap_is_wider_than_pair_bootstrap():
    # 20 tasks in 4 clusters, perfectly correlated within a cluster
    a, b, groups = [], [], []
    for g in range(4):
        for i in range(5):
            a.append(1.0 if g % 2 == 0 else 0.0)
            b.append(0.0)
            groups.append(f"c{g}")
    _, ci_pair = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    _, ci_group = paired_bootstrap_ci(a, b, n_boot=2000, seed=1, groups=groups)
    assert (ci_group[1] - ci_group[0]) > (ci_pair[1] - ci_pair[0])


def test_bootstrap_is_deterministic_and_reports_sizes():
    a = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    b = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    g = ["s1", "s1", "s2", "s2", "s3", "s3"]
    r1 = bootstrap_report(a, b, groups=g, n_boot=500, seed=7)
    r2 = bootstrap_report(a, b, groups=g, n_boot=500, seed=7)
    assert r1 == r2
    assert r1["n"] == 6 and r1["n_clusters"] == 3
    assert r1["resample_unit"] == "group"
    assert 0.0 <= r1["p_one_sided"] <= 1.0


def test_cluster_bootstrap_needs_two_groups():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 0.0], [0.0, 1.0], groups=["s", "s"])


# ------------------------------------------------------------------- power
def test_mde_and_required_units_scale_as_expected():
    se_small = paired_se_binary(0.37, 84, repeats=1)
    se_big = paired_se_binary(0.37, 84, repeats=4)
    assert se_big < se_small
    assert mde_from_se(se_big) < mde_from_se(se_small)
    n1 = required_tasks(0.37, 0.05, repeats=1)
    n4 = required_tasks(0.37, 0.05, repeats=4)
    assert n1 > n4
    assert required_repeats(0.37, 0.05, n_tasks=84) >= 1


def test_design_table_shape():
    rows = design_table(0.37, [84, 168], [1, 4])
    assert len(rows) == 4
    assert {"n_tasks", "repeats", "rollouts", "se", "mde"} <= set(rows[0])


def test_variance_decomposition_detects_pure_sampling_noise():
    import random
    rng = random.Random(0)
    a, b = [], []
    for _ in range(60):
        p = rng.choice([0.2, 0.5, 0.8])
        a.append([1.0 if rng.random() < p else 0.0 for _ in range(8)])
        b.append([1.0 if rng.random() < p else 0.0 for _ in range(8)])
    d = decompose_variance(a, b)
    assert d.sampling_share > 0.5  # repeats are the right lever here


def test_noise_report_reports_clustered_se():
    rates = {f"s{i // 3}_{i % 3}": float(i % 2) for i in range(30)}
    ref = {k: 0.0 for k in rates}
    rep = noise_report(rates, groups=None, reference_rates=ref)
    assert rep["n_tasks"] == 30 and rep["paired"] is True
    assert "se_clustered" in rep and rep["n_clusters"] == 10


# --------------------------------------------------------------- 2x2 / eval
def _cells():
    ids = [f"s{i // 3}_{i % 3}" for i in range(12)]
    base = {t: (i % 2) / 1.0 for i, t in enumerate(ids)}
    return {
        ("t0", "h0"): dict(base),
        ("t0", "h1"): {t: v for t, v in base.items()},
        ("t1", "h0"): {t: v for t, v in base.items()},
        ("t1", "h1"): {t: v + 0.5 for t, v in base.items()},
    }, ids


def test_two_by_two_interaction_value_and_ci():
    cells, ids = _cells()
    rep = two_by_two_report(cells, n_boot=400, seed=3)
    assert rep["n_tasks"] == len(ids)
    # only the (t1,h1) cell is lifted -> interaction equals that lift
    assert rep["interaction"]["value"] == pytest.approx(0.5, abs=1e-9)
    assert rep["interaction"]["ci95"][0] <= rep["interaction"]["value"] <= rep["interaction"]["ci95"][1]
    assert rep["model_gain"]["delta"] == pytest.approx(0.5, abs=1e-9)
    assert rep["harness_gain"]["delta"] == pytest.approx(0.5, abs=1e-9)


def test_two_by_two_requires_all_four_cells():
    cells, _ = _cells()
    del cells[("t0", "h1")]
    with pytest.raises(ValueError):
        two_by_two_report(cells)


def test_per_task_success_excludes_infra_errors():
    trajs = {
        "a_1": [{"success": True, "stop_reason": "completed"},
                {"success": False, "stop_reason": "completed"}],
        "b_1": [{"success": False, "stop_reason": "error"}],
    }
    rates = per_task_success(trajs)
    assert rates == {"a_1": 0.5}
    assert infra_error_count(trajs) == 1


# -------------------------------------------------------------------- arms
def _repair(task_id, levels):
    return {"task_id": task_id, "status": "repaired", "category": "c",
            "chosen_level": levels[0]["level"], "levels": levels}


def _lr(level, kappa, dependence=1.0, rarity=0.2, clean=True, tokens=10.0):
    return {
        "level": level,
        "kappa_per_token": kappa,
        "kappa": {"kappa": kappa * tokens, "mean_tokens": tokens,
                  "dependence": dependence, "rarity": rarity},
        "spliced": {"task_id": "x", "steps": [], "meta": {}},
        "verify": {"replay_success": clean, "replay_mismatch": [] if clean else [3],
                   "help_in_history": False},
    }


def test_clean_levels_filters_replay_mismatch():
    rep = _repair("a_1", [_lr(0, 0.1), _lr(2, 0.2, clean=False)])
    assert [l["level"] for l in clean_levels(rep)] == [0]


def test_msh_arm_picks_min_kappa_and_fixed_arm_filters():
    reps = [
        _repair("a_1", [_lr(0, 0.30), _lr(2, 0.10), _lr(4, 0.90)]),
        _repair("b_1", [_lr(2, 0.40), _lr(4, 0.80)]),
    ]
    msh_states = select_arm_states(reps, "msh")
    assert [(s["task_id"], s["level"]) for s in msh_states] == [("a_1", 2), ("b_1", 2)]
    l4 = select_arm_states(reps, "L4")
    assert [(s["task_id"], s["level"]) for s in l4] == [("a_1", 4), ("b_1", 4)]
    l0 = select_arm_states(reps, "L0")
    assert [s["task_id"] for s in l0] == ["a_1"]
    assert select_arm_states(reps, "warm_only") == []


def test_selection_signal_ablations_use_other_keys():
    reps = [_repair("a_1", [_lr(0, 0.30, dependence=5.0, rarity=0.9),
                            _lr(2, 0.10, dependence=1.0, rarity=0.1)])]
    assert select_arm_states(reps, "dependence")[0]["level"] == 2
    assert select_arm_states(reps, "rarity")[0]["level"] == 2
    assert select_arm_states(reps, "level")[0]["level"] == 0


def test_random_arm_is_deterministic_and_kappa_shuffled_permutes():
    reps = [_repair(f"t{i}_1", [_lr(0, 0.1 * i), _lr(2, 0.5)]) for i in range(6)]
    a = select_arm_states(reps, "random", seed=11)
    b = select_arm_states(reps, "random", seed=11)
    assert a == b
    msh_states = select_arm_states(reps, "msh")
    shuf = select_arm_states(reps, "kappa_shuffled", seed=11)
    assert [s["task_id"] for s in shuf] == [s["task_id"] for s in msh_states]
    assert sorted(s["weight_kappa"] for s in shuf) == sorted(s["kappa_per_token"] for s in msh_states)


def test_unknown_arm_rejected():
    with pytest.raises(ValueError):
        select_arm_states([], "not_an_arm")
    assert "warm_only" in ARMS and "kappa_shuffled" in ARMS


def test_pad_to_budget_equalises_supervised_chars():
    base = [{"messages": [{"role": "assistant", "content": "x" * 100}],
             "assistant_loss": [{"message_index": 0}]}]
    extra = [{"messages": [{"role": "assistant", "content": "y" * 50}],
              "assistant_loss": [{"message_index": 0}]}]
    rows, info = pad_to_budget(base, extra, target=1000)
    assert info["supervised_chars_total"] >= 1000
    assert info["padded_base_records"] > 0
    assert len(rows) == len(base) + len(extra) + info["padded_base_records"]
    assert supervised_chars(base[0]) == 100


# ------------------------------------------------------------------- panel
def test_panel_is_deterministic_and_covers_strata():
    families = {
        "f1": {"difficulty_label": "easy", "capability_primary": "cap_a"},
        "f2": {"difficulty_label": "hard", "capability_primary": "cap_b"},
    }
    failures = [f"f1_{i}" for i in range(1, 7)] + [f"f2_{i}" for i in range(1, 7)]
    p1 = stratified_panel(failures, families, max_n=6, seed=5)
    p2 = stratified_panel(failures, families, max_n=6, seed=5)
    assert p1["task_ids"] == p2["task_ids"]
    assert len(p1["task_ids"]) == 6
    # both strata are represented before either is repeated
    assert p1["strata"][  # noqa: E501
        "unknown|easy|cap_a"] == 3 and p1["strata"]["unknown|hard|cap_b"] == 3
    assert task_meta("f1_2", families)["source"] == "extension"
    assert task_meta("abc_1", families)["source"] == "official"


def test_panel_respects_exclusions_and_per_stratum_cap():
    families = {"f1": {"difficulty_label": "easy", "capability_primary": "cap_a"}}
    failures = [f"f1_{i}" for i in range(1, 9)]
    p = stratified_panel(failures, families, max_n=8, per_stratum=2, seed=1,
                         exclude={"f1_1"})
    assert "f1_1" not in p["task_ids"]
    assert p["n_selected"] <= 2


# ----------------------------------------------------------------- routing
def _repaired(level=2, kappa=0.01, tokens=100):
    return {"status": "repaired", "category": "c", "task_id": "a_1",
            "chosen_level": level,
            "levels": [{"level": level, "kappa_per_token": kappa,
                        "kappa": {"kappa": kappa * tokens, "mean_tokens": tokens},
                        "help_text": "hint"}]}


def test_route_defers_unmeasured_externalization_by_default():
    p = HelpProfile()
    p.add(_repaired(level=2, kappa=0.9))
    p.add(_repaired(level=2, kappa=0.9))
    routes = p.route(0.05)
    assert routes["c"] == "defer"
    routes = p.route(0.05, allow_unmeasured_externalize=True)
    assert routes["c"] == "externalize"


def test_route_uses_measured_gain_and_keeps_external_deployable():
    p = HelpProfile()
    p.add(_repaired(level=2, kappa=0.9))
    p.add(_repaired(level=2, kappa=0.9))
    p.clusters["c"].ext_gain_ci = [-0.1, 0.2]
    assert p.route(0.05)["c"] == "defer"
    p.clusters["c"].ext_gain_ci = [0.01, 0.2]
    assert p.route(0.05)["c"] == "externalize"
    p.clusters["c"].deployable = False
    assert p.route(0.05, keep_deployable=True)["c"] == "defer"


def test_state_routes_are_per_state():
    p = HelpProfile()
    reps = [_repaired(kappa=0.01), _repaired(kappa=0.90)]
    reps[1]["task_id"] = "b_1"
    routes = p.state_routes(reps, 0.5)
    assert routes == {"a_1": "internalize", "b_1": "defer"}


def test_d1_ratio_rule():
    assert deployable_d1([2, 2])
    assert not deployable_d1([2, 4])
    assert deployable_d1_ratio([2, 2, 0])
    assert not deployable_d1_ratio([2, 4])
    assert not deployable_d1_ratio([2, 1])


# --------------------------------------------------------- sft_data (heavy)
def test_build_round_data_refuses_empty_clean_set(tmp_path):
    pytest.importorskip("msh.sft_data")
    from msh.sft_data import build_round_data
    warm = tmp_path / "warm.jsonl"
    warm.write_text('{"task_id": "a_1", "messages": [], "assistant_loss": []}\n')
    with pytest.raises(RuntimeError):
        build_round_data(warm, [{"task_id": "a_1", "status": "multi_step"}],
                         None, None, tmp_path / "out.jsonl")


def test_kappa_weight_matches_formula():
    from msh.arms import kappa_weight
    assert kappa_weight(0.0, 1.0) == 1.0
    assert kappa_weight(1.0, 1.0) == pytest.approx(math.exp(-1.0))
    assert kappa_weight(None, 1.0) == 1.0


def test_keep_help_arm_selects_like_msh_and_injects_hint():
    from msh.arms import inject_help
    reps = [_repair("a_1", [_lr(0, 0.30), _lr(2, 0.10)])]
    reps[0]["levels"][1]["help_text"] = "check both conditions"
    msh_states = select_arm_states(reps, "msh")
    keep = select_arm_states(reps, "keep_help")
    assert [s["level"] for s in keep] == [s["level"] for s in msh_states] == [2]

    rec = {
        "messages": [{"role": "user", "content": "task"},
                     {"role": "assistant", "content": "a*"},
                     {"role": "user", "content": "Output"}],
        "assistant_loss": [{"message_index": 1, "mode": "full"}],
        "meta": {"msh_k_star": 0},
    }
    out = inject_help(rec, "check both conditions", 0)
    assert out["messages"][1]["role"] == "user" and "check both conditions" in out["messages"][1]["content"]
    assert out["assistant_loss"][0]["message_index"] == 2
    assert out["meta"]["help_kept_in_context"] is True
    assert rec["messages"][1]["role"] == "assistant"  # original untouched


def test_profile_history_is_carried_across_rounds():
    from msh.profile import HelpProfile
    from msh.round import _carry_profile

    prev = HelpProfile()
    prev.add(_repaired(level=2, kappa=0.9))
    prev.clusters["c"].ext_gain = 0.05
    prev.clusters["c"].ext_gain_ci = [0.01, 0.09]
    prev.clusters["c"].components = ["ext-c-check_hook-r0"]
    prev.clusters["c"].retention = 0.8
    prev.end_round(0.5)

    new = HelpProfile()
    new.add(_repaired(level=2, kappa=0.4))
    _carry_profile(prev, new)
    c = new.clusters["c"]
    assert c.ext_gain == 0.05 and c.ext_gain_ci == [0.01, 0.09]
    assert c.components == ["ext-c-check_hook-r0"] and c.retention == 0.8
    assert len(c.history) == 1 and new.round == prev.round
    new.end_round(0.5)
    assert len(c.history) == 2 and c.history[-1]["round"] == prev.round + 1


# ------------------------------------------------------- multiplicity + io
def test_holm_bonferroni_matches_reference():
    from msh.stats import holm_bonferroni
    p = {"a": 0.01, "b": 0.04, "c": 0.20}
    out = holm_bonferroni(p, alpha=0.05)
    # step-down: 3*0.01, max(0.03, 2*0.04), max(0.08, 1*0.20)
    assert out["a"]["p_adjusted"] == pytest.approx(0.03)
    assert out["b"]["p_adjusted"] == pytest.approx(0.08)
    assert out["c"]["p_adjusted"] == pytest.approx(0.20)
    assert out["a"]["reject"] and not out["c"]["reject"]


def test_adjust_comparisons_keeps_primary_unadjusted():
    from msh.stats import adjust_comparisons
    comps = {"msh vs warm_only": {"p_one_sided": 0.04},
             "msh vs L4": {"p_one_sided": 0.04}}
    out = adjust_comparisons(comps, primary="msh vs warm_only")
    assert out["msh vs warm_only"]["family"] == "primary"
    assert out["msh vs warm_only"]["p_adjusted"] == 0.04
    assert out["msh vs L4"]["family"] == "secondary"
    assert out["msh vs L4"]["p_adjusted"] == pytest.approx(0.04)  # 1 test in family


def test_select_clean_repairs_rejects_help_in_history():
    pytest.importorskip("msh.sft_data")
    from msh.sft_data import select_clean_repairs
    rows = [{"task_id": "a_1", "status": "repaired", "spliced": {"x": 1},
             "verify": {"replay_success": True, "replay_mismatch": [], "help_in_history": True}}]
    kept, stats = select_clean_repairs(rows, split_map={"a_1": "train"}, allowed_splits={"train"})
    assert kept == [] and stats["skipped_help"] == 1


def test_reference_solution_falls_back_to_solution_py(tmp_path, monkeypatch):
    pytest.importorskip("msh.infopolicy")
    from msh import infopolicy
    gt = tmp_path / "gt"
    gt.mkdir()
    monkeypatch.setattr(infopolicy, "_gt_dir", lambda tid: gt)
    monkeypatch.setattr(infopolicy, "_reference_ids", lambda: {"t_1"})
    # only solution.py exists
    (gt / "solution.py").write_text("# Canary String\nprint('ok')\n")
    assert "print('ok')" in infopolicy.reference_solution("t_1")
    # compiled exists but is canary-only
    (gt / "compiled_solution.py").write_text("# Canary String\n\n")
    assert "print('ok')" in infopolicy.reference_solution("t_1")
    # neither exists
    (gt / "solution.py").unlink()
    with pytest.raises(FileNotFoundError):
        infopolicy.reference_solution("t_1")


def test_rollout_backend_reloads_persisted_episodes(tmp_path, monkeypatch):
    pytest.importorskip("msh.backends")
    import msh.backends as backends
    from msh.harness import DeploymentHarness
    from msh.trace import Trajectory

    rb = backends.RolloutBackend(seed=100, model_name="theta0")
    d = tmp_path / "roll" / "theta0__H0__seed100"
    d.mkdir(parents=True)
    Trajectory(task_id="a_1", harness_id="H0", student="vllm", seed=100,
               success=True, stop_reason="completed").save(d / "a_1.json")

    def boom(payload):  # must not be called: everything is already on disk
        raise AssertionError("rollout should have been skipped")

    monkeypatch.setattr(backends, "_rollout_one", boom)
    out = rb.rollout(["a_1"], DeploymentHarness(harness_id="H0"), out_dir=str(tmp_path / "roll"))
    assert [t.task_id for t in out] == ["a_1"] and out[0].success is True


# ------------------------------------------------- fixed-mix budget (S3 null)
def _rec(chars: int, tag: str) -> dict:
    """A minimal SFT record whose supervised length is exactly ``chars``."""
    return {"messages": [{"role": "assistant", "content": "x" * chars}],
            "assistant_loss": [{"message_index": 0, "mode": "full"}],
            "meta": {"tag": tag}}


def test_allocate_budget_hits_the_requested_repair_share():
    from msh.arms import allocate_budget
    base = [_rec(5000, f"b{i}") for i in range(100)]      # 500k
    extra = [_rec(500, f"r{i}") for i in range(17)]       # 8.5k, i.e. 1.7% appended
    rows, info = allocate_budget(base, extra, target=500_000, repair_share=0.25)
    assert info["mode"] == "fixed_mix"
    # the fill lands within one warm-start record of the target
    assert 0 <= 500_000 - info["supervised_chars_total"] <= 5000
    assert info["repair_repeats"] == 15                   # 15 * 8.5k = 127.5k ~ 25%
    assert abs(info["repair_share_actual"] - 0.25) < 0.01
    assert info["base_records"] < len(base)               # warm-start paid for it
    assert len(rows) == info["base_records"] + info["repair_rows"]


def test_allocate_budget_zero_share_is_warm_only():
    from msh.arms import allocate_budget
    base = [_rec(5000, f"b{i}") for i in range(100)]
    extra = [_rec(500, f"r{i}") for i in range(17)]
    rows, info = allocate_budget(base, extra, target=500_000, repair_share=0.0)
    assert info["repair_rows"] == 0 and info["repair_repeats"] == 0
    assert info["supervised_chars_repair"] == 0
    assert info["base_records"] == 100                    # whole warm-start set


def test_allocate_budget_is_deterministic_and_keeps_rehearsal():
    from msh.arms import allocate_budget
    base = [_rec(5000, f"b{i}") for i in range(100)]
    extra = [_rec(500, f"r{i}") for i in range(17)]
    a, _ = allocate_budget(base, extra, target=500_000, repair_share=0.5, seed=7)
    b, _ = allocate_budget(base, extra, target=500_000, repair_share=0.5, seed=7)
    assert [r["meta"]["tag"] for r in a] == [r["meta"]["tag"] for r in b]
    # even at a 50% repair share the arm keeps warm-start records
    assert sum(1 for r in a if r["meta"]["tag"].startswith("b")) >= 1


def test_allocate_budget_rejects_impossible_shares():
    from msh.arms import allocate_budget
    with pytest.raises(ValueError):
        allocate_budget([_rec(10, "b")], [], target=100, repair_share=1.0)


# --------------------------------------------- sequence-level kappa (S3/P0 null)
def _lvl(level, kpt, ktotal, tokens):
    return {"level": level, "spliced": {"x": 1},
            "verify": {"replay_success": True, "replay_mismatch": [], "help_in_history": False},
            "kappa_per_token": kpt,
            "kappa": {"kappa": ktotal, "dependence": ktotal, "rarity": 0.0,
                      "mean_tokens": tokens}}


def _rep():
    # L0: cheap per token, cheap in total.  L4: cheap per token is impossible here,
    # so use the real S3 shape: long teacher action, kappa_total in the hundreds.
    return {"task_id": "t_1", "status": "repaired", "levels": [
        _lvl(0, 0.02, 1.2, 60.0),
        _lvl(4, 1.40, 770.0, 550.0),
    ]}


def test_kappa_total_reads_the_sequence_level_value():
    from msh.arms import kappa_total
    assert kappa_total(_lvl(4, 1.4, 770.0, 550.0)) == 770.0
    # falls back to per-token * mean_tokens when the dict is missing
    assert kappa_total({"kappa_per_token": 1.4, "kappa": {"mean_tokens": 550.0}}) == 770.0
    assert kappa_total({"kappa_per_token": 1.4}) is None


def test_kappa_metric_selects_and_gates_on_the_sequence_level():
    from msh.arms import select_arm_states
    rep = _rep()
    # per-token metric: L0 wins either way here, but the gate is what differs
    assert select_arm_states([rep], "msh", kappa_metric="per_token")[0]["level"] == 0
    st = select_arm_states([rep], "msh", kappa_metric="total")
    assert st[0]["level"] == 0 and st[0]["kappa_total"] == 1.2
    # The failure mode S3 hit: a long action whose *per-token* kappa passes the
    # gate while its sequence-level kappa is in the hundreds, i.e. exp(-kappa)
    # is zero and the action can never be emitted at temperature 1.0.
    long_action = {"task_id": "t_2", "status": "repaired",
                   "levels": [_lvl(4, 0.4, 220.0, 550.0)]}
    assert select_arm_states([long_action], "msh", kappa_max=0.5)      # per-token gate passes
    assert select_arm_states([long_action], "msh", kappa_total_max=3.0) == []
    assert select_arm_states([long_action], "msh", kappa_metric="total",
                             kappa_total_max=3.0) == []


def test_arm_view_rejects_unknown_views():
    from msh.arms import build_arm_dataset
    with pytest.raises(ValueError):
        build_arm_dataset("msh", [], "warm.jsonl", "out.jsonl", view="suffix_only")


# ------------------------------------- coarse taxonomy + minimal-edit views
def test_coarse_taxonomy_gives_externalisable_clusters():
    from msh.taxonomy import COARSE_CLASSES, coarse_category, coarse_counts
    # the 19 free-form labels the locator produced on the B2 panel
    fine = ["missing_authentication", "wrong_endpoint_and_missing_token",
            "missing_authentication", "wrong_spotify_access_token",
            "incomplete_library_processing", "incomplete_manifest",
            "incomplete_manifest", "missing_pagination",
            "premature_failure_completion", "unverified_completion",
            "premature_task_failure", "overwrite_instead_of_append",
            "wrong_action_deny_instead_of_pay", "incorrect_update_content",
            "wrong_api_endpoint", "wrong_api_parameter", "wrong_api_endpoint",
            "wrong_response_handling", "wrong_report_format",
            "wrong_response_structure", "missing_coworker_filter",
            "missing_existing_review_and_update_logic"]
    assert len(set(fine)) == 19
    counts = coarse_counts(fine)
    assert set(counts) <= set(COARSE_CLASSES)
    # the whole point: n_min=3 becomes reachable, while fine labels never reach it
    assert max(counts.values()) >= 3
    assert sum(1 for v in counts.values() if v >= 3) >= 4
    assert coarse_category("wrong_action_deny_instead_of_pay") == "wrong_action_choice"
    assert coarse_category("overwrite_instead_of_append") == "wrong_write_semantics"
    assert coarse_category("unlocated") == "other" and coarse_category(None) == "other"


def test_diff_spans_isolates_the_edit():
    from msh.preference import diff_spans, diff_stats
    own = "I will pay.\n```python\napis.venmo.pay(amount=10)\n```"
    rep = "I will pay.\n```python\napis.venmo.pay(amount=12, note='rent')\n```"
    spans = diff_spans(rep, own)
    assert spans, "an edited action must produce at least one span"
    edited = "".join(rep[s:e] for s, e in spans)
    assert "12" in edited and "note" in edited
    assert "apis.venmo.pay" not in edited          # the shared code is not supervised
    st = diff_stats(rep, own)
    assert 0 < st["edited_share"] < 1
    # identical actions give no preference signal at all
    assert diff_spans(own, own) == []


def test_preference_pairs_share_the_context_and_skip_missing_trajectories():
    from msh.preference import build_preference_pairs
    failed = {"steps": [
        {"assistant": "step0", "observation": "obs0"},
        {"assistant": "I pay 10.\n```python\napis.venmo.pay(amount=10)\n```",
         "observation": "obs1"},
    ]}
    repairs = [
        {"task_id": "t_1", "status": "repaired", "k_star": 1, "chosen_level": 4,
         "category": "wrong_amount",
         "spliced": {"steps": [{"assistant": "step0"},
                               {"assistant": "I pay 12.\n```python\napis.venmo.pay(amount=12)\n```"}]}},
        {"task_id": "t_2", "status": "repaired", "k_star": 0},   # no trajectory
        {"task_id": "t_3", "status": "multi_step", "k_star": 0},  # not repaired
    ]
    pairs = build_preference_pairs(repairs, {"t_1": failed})
    assert len(pairs) == 1 and pairs[0]["meta"]["n_skipped"] == 1
    p = pairs[0]
    # context is everything before k*, so both sides share the prompt exactly
    assert [m["role"] for m in p["messages"]] == ["assistant", "user"]
    assert "10" in p["rejected"] and "12" in p["chosen"]
    assert p["chosen_spans"] and p["meta"]["edited_share"] < 1


def test_sft_spans_supervise_only_the_edit():
    """``assistant_loss[].spans`` must restrict supervision to the differing tokens."""
    pytest.importorskip("torch")  # scripts.train_sft imports torch
    from scripts.train_sft import SFTDataset
    from tests.test_bugfixes_20261217 import _CharTokenizer

    content = "pay 12 now"
    record = {
        "messages": [{"role": "user", "content": "do it"},
                     {"role": "assistant", "content": content}],
        # only the "12" (offset 4..6) is the edit; everything else stays masked
        "assistant_loss": [{"message_index": 1, "mode": "full", "weight": 1.0,
                            "spans": [(4, 6)]}],
    }
    tok = _CharTokenizer()
    item = SFTDataset([record], tok, max_length=4096)._build(record)
    labels = item["labels"].tolist()
    text = tok.apply_chat_template(record["messages"])
    start = text.rindex(content)
    supervised = [i - start for i, v in enumerate(labels) if v != -100 and i >= start]
    # the two edited characters plus the terminating <|im_end|> span
    assert 4 in supervised and 5 in supervised
    assert not any(0 <= o <= 3 or 7 <= o <= len(content) - 1 for o in supervised)


def test_state_routes_splits_by_sequence_level_kappa():
    """High-kappa_total states must be routable to externalisation, not deferred."""
    from msh.profile import HelpProfile

    def rep(tid, cat, kpt, ktot, tokens, status="repaired"):
        return {"task_id": tid, "status": status, "category": cat, "chosen_level": 4,
                "levels": [{"level": 4, "kappa_per_token": kpt,
                            "kappa": {"kappa": ktot, "mean_tokens": tokens}}]}

    repairs = [
        rep("a_1", "missing_authentication", 0.01, 1.4, 60.0),      # internalisable
        rep("a_2", "missing_authentication", 0.30, 21.0, 70.0),     # borderline
        rep("a_3", "premature_task_failure", 1.30, 435.0, 345.0),  # un-emittable
        rep("a_4", "premature_failure_completion", 1.46, 807.0, 553.0),
        rep("a_5", "unverified_completion", 1.30, 617.0, 446.0),
        rep("a_6", "lonely_category_xyz", 1.20, 300.0, 250.0),      # coarse class n=1
        rep("a_7", "premature_task_failure", 0.0, 0.0, 10.0, status="multi_step"),
    ]
    p = HelpProfile()
    # per-token metric (legacy): the 0.5 gate lets a_2 in, nothing is externalised
    legacy = p.state_routes(repairs, 0.5)
    assert legacy["a_1"] == "internalize" and legacy["a_2"] == "internalize"
    assert legacy["a_3"] == "defer" and legacy["a_6"] == "defer"
    # sequence-level metric with an externalisation band
    routed = p.state_routes(repairs, 25.0, kappa_metric="total",
                            externalize_above=100.0, n_min=3)
    assert routed["a_1"] == "internalize" and routed["a_2"] == "internalize"
    # the three premature_* states share a coarse class of size 3 -> externalise
    assert routed["a_3"] == routed["a_4"] == routed["a_5"] == "externalize"
    # a class with a single state stays deferred (n_min not met)
    assert routed["a_6"] == "defer"
    # a multi_step record is never routed
    assert routed["a_7"] == "defer"


def test_action_only_isolates_the_code_block():
    """The teacher's thought must not be supervised (CoT-Proxy's harmful setting)."""
    from msh.arms import _action_only
    rec = {"messages": [
        {"role": "assistant", "content": "I should authenticate first.\n```python\napis.phone.login()\n```"},
        {"role": "assistant", "content": "no code fence here"},
    ], "assistant_loss": [{"message_index": 0, "mode": "full"},
                         {"message_index": 1, "mode": "full"}],
        "meta": {}}
    out = _action_only(rec)
    assert out["assistant_loss"][0]["mode"] == "code_only"
    # a segment without a fence keeps full, otherwise it would lose all supervision
    assert out["assistant_loss"][1]["mode"] == "full"
    assert out["meta"]["action_only"] is True


def test_regression_gate_reports_its_noise_floor():
    """A no-op component must be visibly above the regression noise floor."""
    from msh.component_eval import TaskOutcomes, compare_outcomes, null_regressions

    ids = [f"s{i // 3}_{i % 3}" for i in range(60)]
    base = TaskOutcomes(ids, [0.25] * 60)          # k=4, uniform rate
    same = TaskOutcomes(ids, [0.25] * 60)
    comp = compare_outcomes(base, same, groups={t: t.rsplit("_", 1)[0] for t in ids},
                            n_boot=200, min_regression_delta=0.0)
    assert comp.n_regressions_any == 0 and comp.gain == 0.0
    # the null expectation for "any drop" at k=4 is large, so a gate on it is noise
    null_any = null_regressions([0.25] * 60, min_regression_delta=0.0, n_sim=400)
    null_big = null_regressions([0.25] * 60, min_regression_delta=0.5, n_sim=400)
    assert null_any > 5 and null_big < null_any / 3
    # a 0.25 drop is one flipped rollout at k=4: it is counted as "any drop"
    # but not as a regression once a magnitude threshold is required
    cand = TaskOutcomes(ids, [0.25] * 59 + [0.0])
    groups = {t: t.rsplit("_", 1)[0] for t in ids}
    strict = compare_outcomes(base, cand, groups=groups, n_boot=200,
                              min_regression_delta=0.25)
    assert strict.regressions == [] and strict.n_regressions_any == 1
    loose = compare_outcomes(base, cand, groups=groups, n_boot=200,
                             min_regression_delta=0.2)
    assert loose.regressions == [ids[-1]]


# ------------------------------------------- trigger specificity (E17 regression)
def test_trigger_specificity_rejects_a_global_pattern():
    from msh.triggers import trigger_specificity

    fail = ["Error: 401 unauthorized"] * 6 + ["Traceback (most recent call last)"] * 6
    succ = ["Output: 3 tasks listed", "Output: note updated", "Output: ok"] * 10

    # a token that is in every observation of both sides is a global rule
    broad = trigger_specificity("Output|Traceback|Error", fail, succ)
    assert not broad["ok"] and any("fires_on_successes" in r for r in broad["reasons"])

    # a signature that only appears on the failure side passes
    narrow = trigger_specificity("401 unauthorized", fail, succ)
    assert narrow["ok"] and narrow["fire_rate_success"] == 0.0
    assert narrow["fire_rate_fail"] == 0.5

    # a pattern that never fires on the failures is useless even if it is rare
    dead = trigger_specificity("zzz-never", fail, succ)
    assert not dead["ok"] and "never_fires_on_failures" in dead["reasons"]


def test_trigger_audit_reads_trajectory_observations(tmp_path):
    import json

    from msh.triggers import audit_candidates, load_observations, observation_texts

    def traj(task, success, outputs):
        return {"task_id": task, "success": success,
                "steps": [{"index": i, "assistant": "x", "code": "y", "output": o}
                          for i, o in enumerate(outputs)]}

    (tmp_path / "f.json").write_text(json.dumps(traj("a_1", False, ["Error 401", "ok"])))
    (tmp_path / "s.json").write_text(json.dumps(traj("b_1", True, ["Output: fine"])))
    assert observation_texts(json.loads((tmp_path / "f.json").read_text())) == ["Error 401", "ok"]
    assert len(load_observations([tmp_path], only_success=True)) == 1
    assert len(load_observations([tmp_path], only_success=False)) == 2

    cands = [{"id": "c1", "kind": "prompt_rule", "cluster": "x",
              "trigger": {"error_pattern": "Output"}}]
    res = audit_candidates(cands, ["Error 401"], ["Output: fine"])
    assert res[0]["ok"] is False and res[0]["candidate"] == "c1"


def test_recurrence_trigger_rescues_an_unspecific_signature():
    """A signature that is not specific on its own can be as a recurrence rule."""
    from msh.triggers import recurrence_table

    pat = "Unexpected parameter"
    # failures repeat the signature, successes hit it once and recover
    fail = [["ok", f"err: {pat}", "ok", f"err: {pat}", "ok"],
            ["ok", f"err: {pat}", "ok"]]
    succ = [["ok", f"err: {pat}", "ok"],
            ["ok", "ok", f"err: {pat}", "ok", "ok", "ok"]]
    rows = {r["after"]: r for r in recurrence_table(pat, fail, succ)}
    assert not rows[1]["ok"]                      # fires on successes at after=1
    assert rows[2]["ok"] and rows[2]["fire_rate_success"] == 0.0
    assert not rows[3]["ok"]                      # never fires at all -> useless


def test_audit_reports_the_recurrence_rescue():
    from msh.triggers import audit_candidates

    pat = "Unexpected parameter"
    fail_t = [["ok", f"err: {pat}", "ok", f"err: {pat}", "ok"]]
    succ_t = [["ok", f"err: {pat}", "ok"]]
    flat_f = [t for tr in fail_t for t in tr]
    flat_s = [t for tr in succ_t for t in tr]
    cand = [{"id": "c1", "kind": "check_hook", "cluster": "endpoint",
             "trigger": {"error_pattern": pat}}]
    res = audit_candidates(cand, flat_f, flat_s, fail_trajs=fail_t, success_trajs=succ_t)[0]
    assert res["ok"] is False and res["ok_if_recurrence"] is True
    assert res["best_after"] == 2


def test_safety_gate_is_not_a_ci_test():
    """At 84 tasks x k=4 the CI resolves ~+-7.5pp, so it cannot be the safety gate."""
    from msh.externalize import ComponentCandidate, EvalComparison, Externalizer

    cand = ComponentCandidate(id="c1", cluster="x", kind="check_hook", text="t",
                              trigger={"error_pattern": "p"})
    # exactly the E19 safety-gate numbers: gain -0.30pp, CI [-5.36, +4.46]pp,
    # no task regressed by more than 0.5
    comp = EvalComparison(gain=-0.003, ci=[-0.0536, 0.0446], n_tasks=84,
                          regressions=[], n_regressions_any=3)
    assert Externalizer.decide(cand, comp, gate_mode="benefit")[0] is False
    ok, why = Externalizer.decide(cand, comp, gate_mode="safety", harm_tolerance=0.02)
    assert ok is True and why == "accepted"
    # a component that really hurts one task by half is still rejected
    bad = EvalComparison(gain=-0.003, ci=[-0.0536, 0.0446], n_tasks=84,
                         regressions=["t1"])
    assert Externalizer.decide(cand, bad, gate_mode="safety",
                               harm_tolerance=0.02)[0] is False


def test_retention_threshold_is_calibrated_to_the_noise():
    """At k=4 the noise floor dominates a fixed hurt-count budget."""
    from msh.component_eval import null_regression_p95

    # 40 retention tasks, k=4: a no-op component drops ~17-21 tasks by chance
    p95_any = null_regression_p95([0.5] * 40, min_regression_delta=0.0)
    assert p95_any >= 10
    # with a magnitude filter the noise floor collapses
    p95_big = null_regression_p95([0.5] * 40, min_regression_delta=0.5)
    assert p95_big < p95_any
    # and it stays finite / small
    assert p95_big <= 8


# ------------------------------------------- two-stage ladder (ell prefilter)
def test_level_result_carries_the_ell_prefilter_evidence():
    """The prefilter must be auditable: how many actions were dropped, and at what ell."""
    from msh.repair import LevelResult

    lr = LevelResult(2, "hint", True, 0, 0)
    assert lr.n_dropped_ell == 0 and lr.dropped_by_ell == []
    lr.n_dropped_ell, lr.dropped_by_ell = 2, [310.5, 480.0]
    d = lr.__dict__
    assert d["n_dropped_ell"] == 2 and d["dropped_by_ell"] == [310.5, 480.0]


def test_repairer_defaults_keep_the_historical_behaviour():
    """ell_max=None must not change anything: the filter is opt-in."""
    import inspect

    from msh.repair import Repairer

    sig = inspect.signature(Repairer.__init__)
    assert sig.parameters["ell_max"].default is None
    from msh.backends import RepairBackend
    assert RepairBackend.__dataclass_fields__["ell_max"].default is None


# ------------------------------------------------------- feedback sweep (P1)
def test_feedback_sweep_prefix_matches_the_deployment_context():
    """The distilled record must show the model exactly what it saw at deployment."""
    from msh.trace import Step, Trajectory
    from scripts.feedback_sweep import _prefix_messages

    traj = Trajectory(task_id="t_1", harness_id="H0", student="vllm", seed=100)
    traj.steps = [
        Step(0, "first\n```python\nprint(1)\n```", "print(1)", "1"),
        Step(1, "second\n```python\nprint(2)\n```", "print(2)", "2"),
    ]
    init = [{"role": "user", "content": "instruction"}]
    prefix = _prefix_messages(traj, 1, init)
    # initial turn + exactly one assistant/observation pair (step 0)
    assert [m["role"] for m in prefix] == ["user", "assistant", "user"]
    assert "print(1)" in prefix[1]["content"] and "print(2)" not in prefix[1]["content"]
    assert "Output:" in prefix[2]["content"]


def test_feedback_sweep_visible_context_excludes_the_failing_action():
    """The leakage audit must only see what the student had already observed."""
    from msh.trace import Step, Trajectory
    from scripts.feedback_sweep import _visible_context

    traj = Trajectory(task_id="t_1", harness_id="H0", student="vllm", seed=100)
    traj.steps = [Step(0, "a", "print('seen')", "out-0"),
                  Step(1, "b", "print('unseen')", "out-1")]
    ctx = _visible_context(traj.steps[:1])
    assert "out-0" in ctx and "print('seen')" in ctx
    assert "out-1" not in ctx and "unseen" not in ctx


def test_feedback_sweep_parses_the_teacher_json():
    from scripts.feedback_sweep import _parse_json

    got = _parse_json('noise {"step": 3, "error": "e", "feedback": "f"} trailing')
    assert got["step"] == 3 and got["feedback"] == "f"
    with pytest.raises(ValueError):
        _parse_json("no json here")


def test_retention_net_is_compared_against_the_noise_band():
    """A net of -1.5 on 40 tasks at k=4 is inside the null band, not evidence of harm."""
    from msh.component_eval import null_net_p95

    rates = [0.25, 0.5, 0.75, 1.0, 0.0] * 8          # 40 tasks, k=4
    band = null_net_p95(rates, n_sim=800)
    assert 1.0 < band < 5.0                            # ~2.75 task units
    assert -1.5 > -band                                # E22's measured net is inside it
    # a net of -5 task units is outside the band and would be real harm
    assert -5.0 < -band


# ------------------------------------- before-action hook (mechanism-level H)
def test_before_action_hook_blocks_only_on_a_failed_precondition():
    """A note cannot fix premature_completion; a precondition block can."""
    from msh.harness import BeforeActionHook

    spec = [{"id": "premature", "block_pattern": "complete_task",
             "note": "Finish only after every requested item exists.",
             "require_present": "created", "max_fires": 2}]
    h = BeforeActionHook(spec)
    # precondition unmet -> blocked, and the action is not executed
    msg = h("supervisor.complete_task()", "nothing has been done yet")
    assert msg and "not executed" in msg and "Finish only after" in msg
    # precondition met -> allowed
    assert h("supervisor.complete_task()", "we created three notes") is None
    # an unrelated action is never blocked
    assert h("print(1)", "created x") is None
    assert h.stats() == {"counts": {"premature": 2}, "fired": {"premature": 1}}


def test_before_action_hook_respects_max_fires():
    from msh.harness import BeforeActionHook

    h = BeforeActionHook([{"id": "r", "block_pattern": "stop", "note": "n",
                           "require_present": "never-there", "max_fires": 1}])
    assert h("stop()", "history") is not None
    assert h("stop()", "history") is None          # budget exhausted, not blocked again
    assert h.stats()["fired"] == {"r": 1}


def test_before_action_spec_is_empty_for_ordinary_components():
    """Components without meta['before_action'] must not silently become validators."""
    from msh.harness import DeploymentHarness

    h = DeploymentHarness(harness_id="H0")
    assert h.before_action_spec() == []


# ------------------------------------------- harness self-evolution (paper 2)
def _cand(cid, scores, parent=None):
    from msh.harness_evolution import HarnessCandidate
    return HarnessCandidate(id=cid, prompt_text="x", parent_id=parent, scores=scores)


def test_pareto_dominance_rejects_an_aggregate_that_hides_a_regression():
    """A big gain on one task must not buy a loss on another."""
    from msh.harness_evolution import dominates

    ids = ["a", "b"]
    parent = {"a": 0.0, "b": 1.0}
    cand = {"a": 1.0, "b": 0.5}          # mean goes up, but b regressed
    # a genuine Pareto trade-off: neither dominates the other
    assert not dominates(cand, parent, ids)
    assert not dominates(parent, cand, ids)
    # a strict improvement everywhere does dominate
    assert dominates({"a": 1.0, "b": 1.0}, parent, ids)


def test_protected_floor_catches_the_solved_task_regression():
    """E18: +1.49pp on dev while costing -22.5pp on already-solved tasks."""
    from msh.harness_evolution import protected_floor_ok

    parent = _cand("p", {"solved_1": 0.75, "solved_2": 0.75, "new": 0.0})
    cand = _cand("c", {"solved_1": 0.25, "solved_2": 0.75, "new": 1.0}, parent="p")
    ok, why = protected_floor_ok(cand, parent, ["solved_1", "solved_2"], tolerance=0.0)
    assert not ok and "protected_drop" in why
    # within tolerance it passes
    ok2, why2 = protected_floor_ok(cand, parent, ["solved_1", "solved_2"], tolerance=0.5)
    assert ok2


def test_proposal_must_keep_the_jinja_placeholders():
    from msh.harness_evolution import parse_proposal, placeholders_present

    good = ('{"rationale": "r", "prompt": "do {{ instruction }} for {{ main_user }} '
            'with {{ app_descriptions }}"}')
    _, prompt = parse_proposal(good)
    assert placeholders_present(prompt)
    _, bad = parse_proposal('{"rationale": "r", "prompt": "just do it"}')
    assert not placeholders_present(bad)


def test_evolution_step_keeps_only_non_dominated_candidates():
    from msh.harness_evolution import HarnessEvolution

    parent = _cand("base", {"a": 0.5, "b": 0.5})
    replies = [
        '{"rationale": "r", "prompt": "p1 {{ instruction }} {{ main_user }} {{ app_descriptions }}"}',
        '{"rationale": "r", "prompt": "p2 {{ instruction }} {{ main_user }} {{ app_descriptions }}"}',
    ]
    # first proposal regresses b, second improves both
    scores = [{"a": 1.0, "b": 0.0}, {"a": 0.6, "b": 0.6}]

    def propose(prompt, traces, clusters):
        return replies.pop(0)

    def evaluate(cand):
        return scores[len(evals)]
    evals = []
    ev = HarnessEvolution(propose, evaluate, val_ids=["a", "b"],
                          protected_ids=["b"], protected_tolerance=0.0, pool=[parent])
    # evaluate() must run once per proposal; wrap to count
    calls = {"n": 0}
    def evaluate2(cand):
        out = scores[calls["n"]]
        calls["n"] += 1
        return out
    ev.evaluate_fn = evaluate2
    kept = ev.step(traces=[], clusters=["c1"], n_proposals=2)
    assert len(kept) == 1 and kept[0].scores == {"a": 0.6, "b": 0.6}
    assert ev.summary()["rejected"] == 1
    assert ev.summary()["best_mean"] == 0.6


# --------------------------------------- synthetic emission grid (D x F)
def test_formatting_never_changes_the_decision_content():
    """D and F must be orthogonal, or the grid cannot separate them."""
    from msh.synthetic import decision_content, make_action
    import random

    rng_a, rng_b = random.Random(7), random.Random(7)
    short = make_action(rng_a, 3, "short")
    long_ = make_action(rng_b, 3, "long")
    # same seed and same D -> same API sequence and arguments
    assert short.calls == long_.calls
    assert decision_content(short.text) == decision_content(long_.text)
    # F really does add bulk
    assert long_.n_chars > 3 * short.n_chars
    # and it dilutes the decision characters
    assert long_.decision_char_ratio() < short.decision_char_ratio()


def test_emission_success_ignores_comments_and_whitespace():
    from msh.synthetic import emission_success, make_action
    import random

    a = make_action(random.Random(3), 3, "long")
    assert emission_success(a.text, a.calls)
    stripped = "\n".join(l.split("#", 1)[0] for l in a.text.splitlines())
    assert emission_success(stripped, a.calls)
    # a reordered call sequence is not accepted: the instruction fixes the order
    assert not emission_success(a.text, list(reversed(a.calls)))
    # a wrong argument value is not accepted
    bad = [(api, {**args, list(args)[0]: "WRONG"}) for api, args in a.calls]
    assert not emission_success(a.text, bad)


def test_decision_spans_cover_only_decision_content():
    from msh.synthetic import make_action
    import random

    a = make_action(random.Random(11), 2, "long")
    covered = "".join(a.text[s:e] for s, e in a.decision_spans)
    for api, args in a.calls:
        assert api in covered
        for k, v in args.items():
            assert k in covered and str(v) in covered
    # comments, the local variable and the guard are formatting, not decisions
    assert "# --- next entry ---" not in covered
    assert "result" not in covered
    assert "pass" not in covered


def test_formatting_carries_no_information_about_the_decision():
    """The per-call comment must be constant.

    The first version emitted ``# step i of n``, which points into the
    instruction's ordered list and so primes which call comes next.  That is a
    leak in the F factor, not a property of formatting.
    """
    from msh.synthetic import make_action
    import random

    a = make_action(random.Random(5), 4, "long")
    comments = [l for l in a.text.splitlines() if l.startswith("# ---")]
    assert len(comments) == 4
    assert len(set(comments)) == 1, "per-call comments must not vary with position"
    assert "step" not in a.text


def test_instruction_does_not_name_the_apis():
    """Headroom invariant: choosing the API must be a real decision.

    The first version listed the calls verbatim, so emitting was copying and
    zero-shot decision_match was 1.00 in every cell (E40).
    """
    from msh.synthetic import APIS, _DESCRIBE, make_grid

    tasks = make_grid(n_per_cell=4, seed=7)
    for t in tasks:
        for api, _ in t.action.calls:
            assert api not in t.instruction
    # every API the grid can draw on has a natural-language phrasing
    assert {api for api, _ in APIS} == set(_DESCRIBE)


def test_fenced_target_parses_and_shifts_decision_spans():
    """Scoring must use the fenced block, with spans shifted back to bare code."""
    from msh.synthetic import (FENCE_OPEN, decision_content, emission_success,
                               fenced, make_action, token_is_decision)
    import random

    a = make_action(random.Random(3), 3, "short")
    f = fenced(a.text)
    assert f.startswith(FENCE_OPEN) and f.endswith("```")
    # the matcher is formatting invariant, so the fence must not break it
    assert emission_success(f, a.calls)
    assert decision_content(f) == decision_content(a.text)
    shift = len(FENCE_OPEN)
    for s, e in a.decision_spans:
        assert f[s + shift:e + shift] == a.text[s:e]
    # a fence token maps to a negative span and is therefore not a decision
    assert not token_is_decision(0 - shift, 3 - shift, a)


def test_token_is_decision_is_tokeniser_agnostic():
    from msh.synthetic import make_action, token_is_decision
    import random

    a = make_action(random.Random(5), 2, "short")
    api_start = a.text.find(a.calls[0][0])
    assert token_is_decision(api_start, api_start + 4, a)
    # a comment/whitespace region is not a decision
    long_a = make_action(random.Random(5), 2, "long")
    head = long_a.text.find("# Resolve")
    assert not token_is_decision(head, head + 8, long_a)


def test_grid_is_deterministic_and_balanced():
    from msh.synthetic import make_grid

    a = make_grid(n_per_cell=3, seed=42)
    b = make_grid(n_per_cell=3, seed=42)
    assert [t.task_id for t in a] == [t.task_id for t in b]
    assert [t.action.text for t in a] == [t.action.text for t in b]
    from collections import Counter
    cells = Counter((t.n_decisions, t.fmt) for t in a)
    assert set(cells.values()) == {3}
    assert len(cells) == 6
