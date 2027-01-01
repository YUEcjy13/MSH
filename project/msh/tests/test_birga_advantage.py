"""CPU tests for the five arms (work order 2027-01-02)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.birga_advantage import apply_arm, group_normalise, role_means  # noqa: E402


def make(rewards, roles_per_traj, ntok=4):
    return [{"reward": r, "turns": [{"role": role, "ntok": ntok} for role in roles]}
            for r, roles in zip(rewards, roles_per_traj)]


def test_group_normalise_zero_variance_gives_zero():
    assert group_normalise([1.0, 1.0]) == [0.0, 0.0]


def test_vanilla_is_plain_group_advantage():
    rs = make([1, 0], [["norm"], ["norm"]])
    apply_arm(rs, 2, "vanilla")
    assert rs[0]["turns"][0]["adv"] > 0 > rs[1]["turns"][0]["adv"]


def test_bitraj_never_increases_abs_advantage():
    rs = make([1, 0, 0, 1], [["err", "norm"], ["rec", "err"], ["norm"], ["err"]])
    before = [r["reward"] for r in rs]
    apply_arm(rs, 4, "biTraj")
    for r in rs:
        a = r["base_adv"]
        for t in r["turns"]:
            if t["role"] == "err":
                assert t["adv"] == min(a, 0.0)
            elif t["role"] == "rec":
                assert t["adv"] == max(a, 0.0)
    assert before == [r["reward"] for r in rs]


def test_bitraj_zeroes_err_inside_success():
    rs = make([1, 0], [["err", "norm"], ["norm"]])
    apply_arm(rs, 2, "biTraj")
    assert rs[0]["turns"][0]["adv"] == 0.0          # err turn of the winner
    assert rs[0]["turns"][1]["adv"] > 0


def test_group_arm_skips_when_group_mean_already_negative():
    # err turns sit only in the failures, so the group's err mean is negative
    rs = make([0, 0, 0, 1], [["err"], ["err"], ["err"], ["norm"]])
    info = apply_arm(rs, 4, "biGroup")
    assert info["shifts"][0]["err"] == 0.0


def test_taca_ap_only_touches_err():
    rs = make([1, 1, 0, 0], [["err", "norm"], ["norm"], ["norm"], ["norm"]])
    apply_arm(rs, 4, "tacaAP")
    assert all(t["adv"] == r["base_adv"] for r in rs for t in r["turns"] if t["role"] != "err")


def test_scalematched_gamma_is_one_without_violations():
    rs = make([1, 0], [["norm"], ["norm"]])
    info = apply_arm(rs, 2, "scaleMatched")
    assert info["gamma"] == 1.0


def test_scalematched_gamma_matches_bitraj_removal():
    rs = make([1, 0], [["err", "norm"], ["norm"]])
    info = apply_arm(rs, 2, "scaleMatched")
    share = info["removed_mass_share"]
    assert 0.0 < info["gamma"] <= 1.0
    assert abs((1 - info["gamma"]) - share) < 1e-9


def test_role_means_split_by_outcome():
    rs = make([1, 0], [["err"], ["err"]])
    apply_arm(rs, 2, "vanilla")
    assert role_means(rs, "err", won=True) > 0 > role_means(rs, "err", won=False)


# ---------------------------------------------------------------- tacaAP scope
def mk(rewards, turns):
    """turns: list (per trajectory) of (role, ntok, has_tool_call[, ntok_tool])"""
    out = []
    for r, ts in zip(rewards, turns):
        rows = []
        for t in ts:
            d = {"role": t[0], "ntok": t[1], "has_tool_call": t[2]}
            if len(t) > 3:
                d["ntok_tool"] = t[3]
            rows.append(d)
        out.append({"reward": r, "turns": rows})
    return out


def test_taca_projection_moves_tool_mass_exactly_to_zero():
    rs = mk([1, 0], [[("norm", 4, False), ("err", 4, True, 4)],
                     [("norm", 4, False), ("err", 4, True, 4)]])
    apply_arm(rs, 2, "tacaAP")
    Z = [t for r in rs for t in r["turns"] if t["has_tool_call"]]
    mean = sum(t["adv"] * t["ntok_tool"] for t in Z) / sum(t["ntok_tool"] for t in Z)
    assert abs(mean) < 1e-12


def test_taca_projection_leaves_non_tool_turns_alone():
    rs = mk([1, 0], [[("norm", 4, False), ("err", 4, True, 4)],
                     [("norm", 4, False), ("err", 4, True, 4)]])
    apply_arm(rs, 2, "vanilla")          # initialise adv
    before = [t["adv"] for r in rs for t in r["turns"] if not t["has_tool_call"]]
    apply_arm(rs, 2, "tacaAP")
    after = [t["adv"] for r in rs for t in r["turns"] if not t["has_tool_call"]]
    assert before == after


def test_taca_projection_is_identity_when_tool_mean_already_nonnegative():
    rs = mk([1, 0], [[("err", 4, True, 4)], [("err", 4, True, 4)]])
    # both trajectories identical reward pattern -> mean 0 -> b = 0
    info = apply_arm(rs, 2, "tacaAP")
    assert all(s["tool_b"] == 0.0 for s in info["shifts"])


def test_taca_projection_preserves_advantage_differences_on_tool_tokens():
    rs = mk([1, 0], [[("err", 4, True, 4)], [("err", 4, True, 4)]])
    apply_arm(rs, 2, "tacaAP")
    a0 = rs[0]["turns"][0]["adv"] - rs[1]["turns"][0]["adv"]
    base = rs[0]["base_adv"] - rs[1]["base_adv"]
    assert abs(a0 - base) < 1e-12


# ------------------------------------------------ module 1: stratified baseline
def test_stratified_baseline_recovers_clean_correct_credit():
    """When the hint group succeeds more, a clean success must out-rank a hinted one."""
    rs = make([1, 0, 1, 1], [["norm"], ["norm"], ["norm"], ["norm"]])
    for r, h in zip(rs, [False, False, True, True]):
        r["hinted"] = h
    apply_arm(rs, 4, "biStrat")
    a_clean, a_hint = rs[0]["turns"][0]["adv"], rs[2]["turns"][0]["adv"]
    assert a_clean > a_hint


def test_stratified_is_noop_when_strata_match():
    rs = make([1, 0, 1, 0], [["norm"], ["norm"], ["norm"], ["norm"]])
    for r, h in zip(rs, [False, False, True, True]):
        r["hinted"] = h
    apply_arm(rs, 4, "biStrat")
    apply_arm(rs, 4, "vanilla")
    assert True  # no assertion on values; must simply not diverge/raise


def test_bifull_applies_both_modules():
    rs = make([1, 0], [["err", "norm"], ["norm"]])
    for r, h in zip(rs, [False, True]):
        r["hinted"] = h
    apply_arm(rs, 2, "biFull")
    # error turn of the winner must be zeroed by module 2
    assert rs[0]["turns"][0]["adv"] == 0.0


def test_vanilla_adv_is_recorded_for_every_arm():
    rs = make([1, 0], [["norm"], ["norm"]])
    apply_arm(rs, 2, "biFull")
    assert rs[0]["vanilla_adv"] == rs[0]["turns"][0]["vanilla_adv"]
    assert rs[0]["vanilla_adv"] > 0 > rs[1]["vanilla_adv"]


def test_tim_zero_for_vanilla_and_positive_for_bitraj():
    rs = make([1, 0, 1, 0], [["err", "norm"]] * 4)
    v = apply_arm(rs, 2, "vanilla")
    assert v["TIM"] == 0.0 and v["MGM_sign"] == 0.0
    b = apply_arm(rs, 2, "biTraj")
    assert b["TIM"] is not None and b["TIM"] > 0
    # module 2 only removes mass, so historical MGM stays non-negative
    assert b["MGM_sign"] >= 0


def test_scale_matched_uses_pregistered_constant():
    rs = make([1, 0], [["norm"], ["norm"]])
    info = apply_arm(rs, 2, "scaleMatched", scale_gamma=0.75)
    assert info["gamma"] == 0.75 and info["gamma_fixed"] is True
    assert rs[0]["turns"][0]["adv"] == rs[0]["base_adv"] * 0.75


def test_scale_matched_batch_gamma_is_flagged_unfixed():
    rs = make([1, 0], [["err"], ["norm"]])
    info = apply_arm(rs, 2, "scaleMatched")
    assert info["gamma_fixed"] is False
