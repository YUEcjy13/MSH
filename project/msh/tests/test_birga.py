"""CPU unit tests for the Bi-RGA advantage transforms (work order Step 1)."""
import math

from scripts.hijack_grpo_mbpp import (
    Rollout, Turn, bilateral_shift, group_advantages, shrunk_baseline,
)


def _roll(reward, roles, intercepted=None):
    r = Rollout(task="t")
    r.reward = reward
    r.intercepted = (any(x == "err" for x in roles) if intercepted is None else intercepted)
    for role in roles:
        r.turns.append(Turn(role, "p", "c", 10))
    return r


def test_empty_subgroup_falls_back_to_group_mean():
    assert shrunk_baseline([], 0.5, 2.0) == 0.5


def test_shrinkage_moves_toward_subgroup_with_size():
    mu = 0.5
    small = shrunk_baseline([1.0], mu, 2.0)   # (1*1 + 2*0.5)/3 = 0.6667
    large = shrunk_baseline([1.0] * 100, mu, 2.0)  # (100 + 1)/102 = 0.9902
    assert abs(small - 0.6667) < 1e-3
    assert large > small
    assert large < 1.0


def test_bilateral_shift_makes_err_mean_nonpositive():
    vals = [1.0, 2.0, 0.5]
    sh = bilateral_shift(vals)
    new = [v + sh for v in vals]
    assert sum(new) / len(new) <= 1e-12


def test_bilateral_shift_makes_rec_mean_nonnegative():
    vals = [-1.0, -2.0, -0.5]
    sh = -bilateral_shift([-v for v in vals])
    new = [v + sh for v in vals]
    assert sum(new) / len(new) >= -1e-12


def test_projection_is_uniform_shift_per_role():
    rs = [_roll(1.0, ["err", "rec"]), _roll(0.0, ["err", "rec"])]
    advs, _, _ = group_advantages(rs, "biFull")
    shifts = {adv["shift"]["err"] for adv in advs}
    assert len(shifts) == 1  # every err token gets the same offset


def test_sum_advantage_not_forced_to_zero_after_stratification():
    # two clean + six intercepted, different rewards -> stratified baseline
    # differs from the group mean, so sum A is generally non-zero.
    rs = ([_roll(1.0, ["attempt"], intercepted=False) for _ in range(2)] +
          [_roll(0.0, ["err"], intercepted=True) for _ in range(6)])
    advs, _, _ = group_advantages(rs, "biStrat")
    total = sum(a["A"] for a in advs)
    assert abs(total) > 1e-6  # recorded, not forced to zero


def test_empty_role_branch_is_noop():
    rs = [_roll(1.0, ["attempt"]), _roll(0.0, ["attempt"])]
    advs, _, _ = group_advantages(rs, "biFull")
    assert all(a["shift"]["err"] == 0.0 and a["shift"]["rec"] == 0.0 for a in advs)


def test_turn_roles_share_one_set_per_turn():
    r = _roll(1.0, ["err", "rec", "err"])
    roles = [t.role for t in r.turns]
    assert roles == ["err", "rec", "err"]
    assert all(hasattr(t, "ntok") for t in r.turns)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
