"""Empirical-Bayes shrinkage: the weight property, the closing behaviour, and the
unbiased-variance requirement (work order 2027-01-13 P0-1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.birga_advantage import apply_arm  # noqa: E402
from scripts.eb import (batch_stats, eb_weight, eta_from_weight,  # noqa: E402
                        shrink_baselines, window_tau2)


def make(rewards, hints, roles_per_traj=None, ntok=4):
    roles_per_traj = roles_per_traj or [["norm"]] * len(rewards)
    return [{"reward": r, "hinted": h,
             "turns": [{"role": role, "ntok": ntok} for role in roles]}
            for r, h, roles in zip(rewards, hints, roles_per_traj)]


def test_weight_is_tau2_over_tau2_plus_v():
    for tau2, v in [(0.04, 0.10), (0.01, 0.04), (0.2, 0.05)]:
        assert abs(eb_weight(tau2, v) - tau2 / (tau2 + v)) < 1e-12


def test_weight_matches_the_eta_form_of_the_stratified_baseline():
    """|S|/(|S|+eta) must equal tau2/(tau2+v) -- the property, not the formula."""
    tau2, v, s = 0.04, 0.0429, 4
    w = eb_weight(tau2, v)
    eta = eta_from_weight(w, s)
    assert abs(s / (s + eta) - w) < 1e-12


def test_no_heterogeneity_switches_module_one_off():
    # identical strata in every group -> every d is 0 -> tau2 = 0 -> weight 0
    # hinted = [1,0,1,0] and clean = [1,0,1,0]: identical strata, d = 0 in every group
    ro = make([1, 1, 0, 0, 1, 1, 0, 0], [True, False] * 4)
    info = apply_arm(ro, 8, "biStratEB", eb_window=[])
    assert info["eb_weight"] == 0.0
    assert info["TIM"] is not None and info["TIM"] < 0.02
    van = make([1, 1, 0, 0, 1, 1, 0, 0], [True, False] * 4)
    apply_arm(van, 8, "vanilla")
    assert abs(ro[0]["base_adv"] - van[0]["base_adv"]) < 1e-12


def test_positive_gap_gives_positive_weight_and_shrinks_less_than_fixed_eta():
    # hinted stratum clearly better in every group
    ro = make([1, 1, 1, 1, 0, 0, 0, 0], [True] * 4 + [False] * 4)
    info = apply_arm(ro, 8, "biStratEB", eb_window=[])
    assert info["eb_weight"] > 0
    fixed = make([1, 1, 1, 1, 0, 0, 0, 0], [True] * 4 + [False] * 4)
    fi = apply_arm(fixed, 8, "biStrat")
    # a deterministic +50pp gap gives w near 1, stronger than the fixed eta=2 (w=2/3)
    assert info["eb_weight"] > 0.9
    assert info["TIM"] > fi["TIM"]


def test_plugin_variance_is_biased_but_unbiased_correction_is_not():
    """m(1-m)/|S| understates Var(mean); batch_stats must use /(|S|-1)."""
    ro = make([1, 1, 0, 1, 0, 0, 0, 0], [True, False] * 4)
    st = batch_stats(ro, 8)[0]
    mh, mc = 1 / 4, 2 / 4                     # hinted [1,0,0,0], clean [1,1,0,0]
    expect = mh * (1 - mh) / 3 + mc * (1 - mc) / 3
    assert abs(st["v"] - expect) < 1e-12
    plug = mh * (1 - mh) / 4 + mc * (1 - mc) / 4
    assert st["v"] > plug                     # the unbiased correction inflates v


def test_window_pools_groups_and_can_reopen_after_a_quiet_step():
    window = []
    batches = ([1, 1, 1, 1, 0, 0, 1, 0], [1, 1, 0, 1, 0, 1, 1, 0])
    for grp in batches:
        apply_arm(make(grp, [True] * 4 + [False] * 4), 8, "biStratEB", eb_window=window)
    assert len(window) == 2
    tau2, v = window_tau2(window)
    assert tau2 > 0 and v > 0                 # mixed Bernoulli draws keep both positive
    w = eb_weight(tau2, v)
    assert 0 < w < 1
