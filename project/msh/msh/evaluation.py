"""Offline 2×2 evaluation and interaction term (design §9).

The four cells are:
  J(theta_t, H_t), J(theta_t, H_0), J(theta_0, H_t), J(theta_0, H_0).

Interaction:
  I_t = J(theta_t,H_t) - J(theta_t,H_0) - J(theta_0,H_t) + J(theta_0,H_0).

All functions are CPU-only and accept already-aggregated scores, so a run can
be recomputed from stored manifests without rerunning the environment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from msh.search import paired_bootstrap_ci


def interaction_term(j_theta_h: float, j_theta_h0: float,
                     j_theta0_h: float, j_theta0_h0: float) -> float:
    return j_theta_h - j_theta_h0 - j_theta0_h + j_theta0_h0


@dataclass
class TwoByTwo:
    theta_h: float
    theta_h0: float
    theta0_h: float
    theta0_h0: float

    @property
    def interaction(self) -> float:
        return interaction_term(self.theta_h, self.theta_h0, self.theta0_h, self.theta0_h0)

    @property
    def harness_gain(self) -> float:
        return self.theta_h - self.theta_h0

    @property
    def model_gain(self) -> float:
        return self.theta_h - self.theta0_h

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update({"interaction": self.interaction, "harness_gain": self.harness_gain,
                  "model_gain": self.model_gain})
        return d


def paired_delta(a: list[float], b: list[float], n_boot: int = 2000,
                 seed: int = 20261214) -> dict:
    """Mean(a-b), 95% paired bootstrap CI, and n."""
    mean, ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"delta": mean, "ci95": ci, "n": len(a)}
