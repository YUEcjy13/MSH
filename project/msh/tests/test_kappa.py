import math
import random

import pytest

from msh.kappa import exact_kappa, kappa_hat


def test_decomposition_is_exact():
    pi_level = [0.5, 0.3, 0.15, 0.05]
    pi_student = [0.1, 0.2, 0.3, 0.4]
    accept = [True, False, True, False]
    kl, dep, rar = exact_kappa(pi_level, pi_student, accept)
    assert kl == pytest.approx(dep + rar, abs=1e-12)


def test_level0_dependence_is_zero_and_rarity_is_rejection_cost():
    pi = [0.05, 0.15, 0.8]
    accept = [True, False, False]
    kl, dep, rar = exact_kappa(pi, pi, accept)
    assert dep == pytest.approx(0.0, abs=1e-12)
    assert kl == pytest.approx(math.log(1 / 0.05))


def test_estimator_converges_to_exact_kl():
    rng = random.Random(0)
    pi_level = [0.4, 0.3, 0.2, 0.1]
    pi_student = [0.05, 0.25, 0.3, 0.4]
    accept = [True, True, False, False]
    exact, _, _ = exact_kappa(pi_level, pi_student, accept)
    m = 200_000
    draws = rng.choices(range(4), weights=pi_level, k=m)
    acc = [i for i in draws if accept[i]]
    est = kappa_hat(
        2,
        [math.log(pi_level[i]) for i in acc],
        [math.log(pi_student[i]) for i in acc],
        n_sampled=m,
    )
    assert est.kappa == pytest.approx(exact, abs=0.01)


def test_teacher_action_kappa_is_surprisal():
    est = kappa_hat(4, [0.0], [-9.0], n_sampled=1)
    assert est.kappa == pytest.approx(9.0)


def test_no_accepted_returns_none():
    assert kappa_hat(1, [], [], n_sampled=4) is None
