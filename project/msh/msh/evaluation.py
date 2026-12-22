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
from statistics import mean

from msh.search import bootstrap_report, paired_bootstrap_ci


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
                 seed: int = 20261214, groups: list[str] | None = None) -> dict:
    """Mean(a-b), 95% paired bootstrap CI, and n."""
    mean, ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed, groups=groups)
    return {"delta": mean, "ci95": ci, "n": len(a)}


# ------------------------------------------------------------------ per-task
def per_task_success(trajs_by_task: dict[str, list]) -> dict[str, float]:
    """Per-task success rate over repeated rollouts.

    ``trajs_by_task`` maps task_id -> list of Trajectory-like objects (or dicts)
    with a ``success`` attribute/key.  Infrastructure errors
    (``stop_reason == "error"``) are *excluded* from the denominator and
    reported separately by :func:`infra_error_count`, because counting a
    crashed episode as a model failure biases J downward.
    """
    out: dict[str, float] = {}
    for tid, trajs in trajs_by_task.items():
        usable = [t for t in trajs if _stop_reason(t) != "error"]
        if not usable:
            continue
        out[tid] = sum(1 for t in usable if _success(t)) / len(usable)
    return out


def _success(t) -> bool:
    return bool(t.get("success") if isinstance(t, dict) else getattr(t, "success", False))


def _stop_reason(t) -> str:
    if isinstance(t, dict):
        return str(t.get("stop_reason") or "")
    return str(getattr(t, "stop_reason", "") or "")


def infra_error_count(trajs_by_task: dict[str, list]) -> int:
    return sum(1 for trajs in trajs_by_task.values() for t in trajs if _stop_reason(t) == "error")


def trigger_stats(trajs_by_task: dict[str, list]) -> dict:
    """Aggregate component firing counts from the trajectories.

    A "0.0pp" harness cell is uninterpretable without knowing whether the
    component fired at all (E18): a component that never triggers and one that
    triggers on every task both produce a null effect for different reasons.
    ``hook_counts``/``hook_fired`` come from the recovery hook, ``before_action``
    from the pre-execution validator.
    """
    n = 0
    counts: dict[str, int] = {}
    fired: dict[str, int] = {}
    blocks = 0
    for trajs in trajs_by_task.values():
        for t in trajs:
            n += 1
            meta = getattr(t, "meta", {}) or {}
            for k, v in (meta.get("hook_counts") or {}).items():
                counts[k] = counts.get(k, 0) + int(v)
            for k, v in (meta.get("hook_fired") or {}).items():
                fired[k] = fired.get(k, 0) + int(v)
            blocks += int(meta.get("before_action_blocks") or 0)
            ba = meta.get("before_action") or {}
            for k, v in (ba.get("counts") or {}).items():
                counts[k] = counts.get(k, 0) + int(v)
            for k, v in (ba.get("fired") or {}).items():
                fired[k] = fired.get(k, 0) + int(v)
    return {"n_rollouts": n, "blocks": blocks,
            "hook_counts": counts, "hook_fired": fired}


def task_groups(task_ids: list[str], groups: dict[str, str] | None = None) -> list[str]:
    """Cluster label per task: explicit mapping, else the AppWorld scenario prefix."""
    if groups:
        return [str(groups.get(t, t.rsplit("_", 1)[0])) for t in task_ids]
    return [t.rsplit("_", 1)[0] for t in task_ids]


def two_by_two_report(cells: dict[tuple[str, str], dict[str, float]],
                      groups: dict[str, str] | None = None,
                      n_boot: int = 2000, seed: int = 20261214) -> dict:
    """Full 2x2 from per-task scores, with a cluster-bootstrap CI for I_t.

    ``cells`` maps ``(theta, harness)`` -> ``{task_id: score}`` for exactly the
    four combinations of two thetas and two harnesses.  The interaction is
    computed per task,

        I_i = (y[theta1,H1] - y[theta1,H0]) - (y[theta0,H1] - y[theta0,H0]),

    so ``mean_i I_i`` equals the aggregate interaction term and its bootstrap
    CI respects the pairing and the scenario clustering.  Only tasks scored in
    all four cells are used; the count is reported so a partially finished run
    cannot be mistaken for a complete one.
    """
    thetas = sorted({k[0] for k in cells})
    harnesses = sorted({k[1] for k in cells})
    if len(thetas) != 2 or len(harnesses) != 2:
        raise ValueError(f"need exactly 2 thetas x 2 harnesses, got {thetas} x {harnesses}")
    (t0, t1), (h0, h1) = thetas, harnesses
    required = {(t0, h0), (t0, h1), (t1, h0), (t1, h1)}
    missing = required - set(cells)
    if missing:
        raise ValueError(f"missing cells: {sorted(missing)}")
    common = set(cells[(t0, h0)])
    for key in required:
        common &= set(cells[key])
    ids = sorted(common)
    if not ids:
        raise ValueError("no task is scored in all four cells")

    def col(key):
        return [cells[key][t] for t in ids]

    j = {f"{t}|{h}": mean(col((t, h))) for t in (t0, t1) for h in (h0, h1)}
    inter = [(cells[(t1, h1)][t] - cells[(t1, h0)][t]) - (cells[(t0, h1)][t] - cells[(t0, h0)][t])
             for t in ids]
    labs = task_groups(ids, groups)
    rep = bootstrap_report(inter, [0.0] * len(inter), groups=labs, n_boot=n_boot, seed=seed)
    model_gain = [cells[(t1, h1)][t] - cells[(t0, h1)][t] for t in ids]
    harness_gain = [cells[(t1, h1)][t] - cells[(t1, h0)][t] for t in ids]
    return {
        "thetas": [t0, t1], "harnesses": [h0, h1],
        "n_tasks": len(ids), "n_clusters": rep["n_clusters"],
        "tasks": ids, "J": j,
        "interaction": {"value": rep["delta"], "ci95": rep["ci95"], "se": rep["se"],
                        "p_one_sided": rep["p_one_sided"]},
        "model_gain": bootstrap_report(model_gain, [0.0] * len(ids), groups=labs,
                                       n_boot=n_boot, seed=seed),
        "harness_gain": bootstrap_report(harness_gain, [0.0] * len(ids), groups=labs,
                                         n_boot=n_boot, seed=seed),
        "resample_unit": rep["resample_unit"],
    }

