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
from msh.search import paired_bootstrap_ci


@dataclass
class TaskOutcomes:
    task_ids: list[str]
    success: list[int]
    cost: dict = field(default_factory=dict)
    notes: str = ""


def compare_outcomes(base: TaskOutcomes, cand: TaskOutcomes) -> EvalComparison:
    """Pair by task id; positive means the component helped."""
    bmap = dict(zip(base.task_ids, base.success))
    cmap = dict(zip(cand.task_ids, cand.success))
    common = [t for t in base.task_ids if t in cmap and t in bmap]
    if not common:
        return EvalComparison(gain=0.0, ci=[0.0, 0.0], n_tasks=0, notes="no_common_tasks")
    b = [float(bmap[t]) for t in common]
    c = [float(cmap[t]) for t in common]
    delta = sum(c) / len(c) - sum(b) / len(b)
    _, ci = paired_bootstrap_ci(c, b)
    regressions = [t for t in common if cmap[t] < bmap[t]]
    improvements = [t for t in common if cmap[t] > bmap[t]]
    cost = {k: float(cand.cost.get(k, 0.0)) - float(base.cost.get(k, 0.0))
            for k in set(base.cost) | set(cand.cost)}
    return EvalComparison(gain=delta, ci=ci, n_tasks=len(common),
                          regressions=regressions, cost=cost,
                          notes=f"improvements={len(improvements)} regressions={len(regressions)}")


class ComponentEvaluator:
    """Evaluate H0 vs H0+component on a fixed task list."""

    def __init__(self, evaluate_harness: Callable[[DeploymentHarness, list[str]], TaskOutcomes],
                 tasks: list[str]):
        self.evaluate_harness = evaluate_harness
        self.tasks = list(tasks)

    def __call__(self, candidate, theta_path: str = "") -> EvalComparison:
        h0 = DeploymentHarness(harness_id="H0")
        h1 = DeploymentHarness.from_dict(h0.to_dict())
        h1.add(candidate.to_component(active=True))
        base = self.evaluate_harness(h0, self.tasks)
        cand = self.evaluate_harness(h1, self.tasks)
        return compare_outcomes(base, cand)
