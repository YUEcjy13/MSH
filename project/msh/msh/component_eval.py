"""Paired dev_sel acceptance for a deployment-harness component.

The externalizer is not allowed to accept a component from its own cluster's
repair rate alone: the component is added to the full deployment harness and
compared with the same student on the same dev_sel tasks.  This module owns
that paired comparison; the actual rollouts are injected.
"""

from __future__ import annotations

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


def compare_outcomes(base: TaskOutcomes, cand: TaskOutcomes,
                     groups: dict[str, str] | None = None,
                     n_boot: int = 2000, seed: int = 20261214) -> EvalComparison:
    """Pair by task id; positive means the component helped.

    The reported ``gain`` is the **paired** mean difference, so its centre
    matches the bootstrap CI (the old marginal difference could disagree with
    the CI whenever the two arms did not score exactly the same tasks).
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
    regressions = [t for t in common if cmap[t] < bmap[t]]
    improvements = [t for t in common if cmap[t] > bmap[t]]
    cost = {k: float(cand.cost.get(k, 0.0)) - float(base.cost.get(k, 0.0))
            for k in set(base.cost) | set(cand.cost)}
    return EvalComparison(gain=delta, ci=ci, n_tasks=len(common),
                          regressions=regressions, cost=cost,
                          notes=(f"improvements={len(improvements)} regressions={len(regressions)} "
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
