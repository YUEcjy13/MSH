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
