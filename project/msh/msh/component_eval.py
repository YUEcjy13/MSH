"""Paired dev_sel acceptance for a deployment-harness component.

The externalizer is not allowed to accept a component from its own cluster's
repair rate alone: the component is added to the full deployment harness and
compared with the same student on the same dev_sel tasks.  This module owns
that paired comparison; the actual rollouts are injected.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from msh.externalize import EvalComparison
from msh.harness import DeploymentHarness
from msh.search import bootstrap_report, paired_bootstrap_ci


@dataclass
class TaskOutcomes:
    task_ids: list[str]
    success: list[int]
    cost: dict = field(default_factory=dict)
    notes: str = ""


def _groups_for(task_ids: list[str], groups: dict[str, str] | None) -> list[str] | None:
    """Cluster labels for the bootstrap, or None when clustering is impossible.

    Defaults to the AppWorld scenario prefix.  With a single cluster the
    cluster bootstrap is undefined, so we fall back to pairing by task.
    """
    labels = [str(groups.get(t, t.rsplit("_", 1)[0])) if groups else t.rsplit("_", 1)[0]
              for t in task_ids]
    return labels if len(set(labels)) >= 2 else None


def _infer_repeats(rates: list[float], max_k: int = 16) -> int:
    """Smallest ``k`` such that every rate is a multiple of ``1/k``."""
    for k in range(1, max_k + 1):
        if all(abs(r * k - round(r * k)) < 1e-6 for r in rates):
            return k
    return 1


def null_regressions(base_rates: list[float], min_regression_delta: float = 0.0,
                     n_sim: int = 2000, seed: int = 20261214) -> float:
    """Expected number of "regressions" for a component with **no** effect.

    Both arms are simulated as ``k`` independent Bernoulli draws at the observed
    base rate, and a task counts when the candidate arm comes out lower by more
    than ``min_regression_delta``.  This is the noise floor of the regression
    gate: an acceptance rule that rejects on "any decrease" rejects a no-op
    component most of the time (for p=0.2, k=4 that is ~32% of the tasks).
    """
    if not base_rates:
        return 0.0
    k = _infer_repeats(base_rates)
    rng = random.Random(seed)
    total = 0
    for _ in range(n_sim):
        cnt = 0
        for p in base_rates:
            b = sum(1 for _ in range(k) if rng.random() < p) / k
            c = sum(1 for _ in range(k) if rng.random() < p) / k
            if b - c > min_regression_delta:
                cnt += 1
        total += cnt
    return total / n_sim


def null_regression_p95(base_rates: list[float], min_regression_delta: float = 0.0,
                        n_sim: int = 2000, seed: int = 20261214,
                        repeats: int | None = None) -> float:
    """95th percentile of the "regressions" count for a component with no effect.

    The retention gate needs a threshold that is *calibrated to the noise*: at
    k=4 a single flipped rollout moves a task by 0.25, so "the task got worse"
    happens for roughly a third of the tasks by chance.  Rejecting when more
    tasks got worse than ``h_max=0`` therefore rejects every component,
    including a perfect no-op.  The null percentile is the smallest count that
    a no-op would exceed only 5% of the time.

    ``repeats`` should be passed by callers that know k.  Inferring it from the
    rates is ambiguous when every task was solved every time (all rates are
    1.0, which also satisfies k=1): the inferred noise then collapses to zero.
    """
    if not base_rates:
        return 0.0
    k = repeats or _infer_repeats(base_rates)
    rng = random.Random(seed)
    counts = []
    for _ in range(n_sim):
        cnt = 0
        for p in base_rates:
            b = sum(1 for _ in range(k) if rng.random() < p) / k
            c = sum(1 for _ in range(k) if rng.random() < p) / k
            if b - c > min_regression_delta:
                cnt += 1
        counts.append(cnt)
    counts.sort()
    return float(counts[int(0.95 * (len(counts) - 1))])


def null_net_p95(base_rates: list[float], n_sim: int = 2000, seed: int = 20261214,
                 quantile: float = 0.05, repeats: int | None = None) -> float:
    """5th percentile of the *net* effect (sum of per-task deltas) under the null.

    The retention gate used to reject a candidate when the net effect on the
    already-solved tasks was below zero.  With 40 tasks at k=4 the net has a
    standard deviation of ~1.6 task units (0.25 per task per arm, x sqrt(2)),
    so a net of -1.5 -- exactly what E22 measured -- is *inside* the null
    band and says nothing about harm.  This returns the magnitude below which
    the net is indistinguishable from a no-op: a candidate may only be rejected
    for harm when ``net < -null_net_p95``.
    """
    if not base_rates:
        return 0.0
    k = repeats or _infer_repeats(base_rates)
    rng = random.Random(seed)
    nets = []
    for _ in range(n_sim):
        net = 0.0
        for p in base_rates:
            b = sum(1 for _ in range(k) if rng.random() < p) / k
            c = sum(1 for _ in range(k) if rng.random() < p) / k
            net += c - b
        nets.append(net)
    nets.sort()
    idx = min(len(nets) - 1, max(0, int(quantile * len(nets))))
    return -nets[idx]   # positive magnitude: the worst net a no-op produces 5% of the time


def compare_outcomes(base: TaskOutcomes, cand: TaskOutcomes,
                     groups: dict[str, str] | None = None,
                     n_boot: int = 2000, seed: int = 20261214,
                     min_regression_delta: float = 0.0) -> EvalComparison:
    """Pair by task id; positive means the component helped.

    The reported ``gain`` is the **paired** mean difference, so its centre
    matches the bootstrap CI (the old marginal difference could disagree with
    the CI whenever the two arms did not score exactly the same tasks).

    ``min_regression_delta`` is the drop (in success rate) a task must show to
    count as a regression.  With ``k`` repeats per task a single flipped rollout
    moves the rate by ``1/k``, so "any decrease" is mostly sampling noise: for a
    component with **no** effect and per-task rate 0.2 at k=4, ~32% of the tasks
    come out lower by chance.  ``null_regressions`` reports that noise floor
    (simulated from the base rates), so a report can say whether the observed
    count is above or below what a no-op would produce.
    """
    bmap = dict(zip(base.task_ids, base.success))
    cmap = dict(zip(cand.task_ids, cand.success))
    common = [t for t in base.task_ids if t in cmap and t in bmap]
    if not common:
        return EvalComparison(gain=0.0, ci=[0.0, 0.0], n_tasks=0, notes="no_common_tasks")
    b = [float(bmap[t]) for t in common]
    c = [float(cmap[t]) for t in common]
    labels = _groups_for(common, groups)
    rep = bootstrap_report(c, b, groups=labels, n_boot=n_boot, seed=seed)
    delta = rep["delta"]
    ci = rep["ci95"]
    any_drop = [t for t in common if cmap[t] < bmap[t]]
    regressions = [t for t in common if bmap[t] - cmap[t] > min_regression_delta]
    improvements = [t for t in common if cmap[t] > bmap[t]]
    null = null_regressions(b, min_regression_delta=min_regression_delta, seed=seed)
    cost = {k: float(cand.cost.get(k, 0.0)) - float(base.cost.get(k, 0.0))
            for k in set(base.cost) | set(cand.cost)}
    return EvalComparison(gain=delta, ci=ci, n_tasks=len(common),
                          regressions=regressions, cost=cost,
                          null_regressions=null,
                          n_regressions_any=len(any_drop),
                          notes=(f"improvements={len(improvements)} "
                                 f"regressions={len(regressions)} "
                                 f"(any_drop={len(any_drop)}, "
                                 f"null_expected={null:.1f}, "
                                 f"min_delta={min_regression_delta}) "
                                 f"regression_rate={len(regressions) / len(common):.3f} "
                                 f"resample={rep['resample_unit']} n_clusters={rep['n_clusters']} "
                                 f"p_one_sided={rep['p_one_sided']:.4f}"))


class ComponentEvaluator:
    """Evaluate H0 vs H0+component on a fixed task list."""

    def __init__(self, evaluate_harness: Callable[[DeploymentHarness, list[str]], TaskOutcomes],
                 tasks: list[str], groups: dict[str, str] | None = None):
        self.evaluate_harness = evaluate_harness
        self.tasks = list(tasks)
        self.groups = groups

    def __call__(self, candidate, theta_path: str = "") -> EvalComparison:
        h0 = DeploymentHarness(harness_id="H0")
        h1 = DeploymentHarness.from_dict(h0.to_dict())
        h1.add(candidate.to_component(active=True))
        base = self.evaluate_harness(h0, self.tasks)
        cand = self.evaluate_harness(h1, self.tasks)
        return compare_outcomes(base, cand, groups=self.groups)
