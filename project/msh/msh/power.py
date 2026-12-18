"""Noise, power and minimum-detectable-effect helpers for the MSH protocol.

The protocol needs three numbers *before* any GPU time is spent:

1. how noisy a paired comparison is at the current evaluation design
   (tasks x repeats, clustered by scenario/family);
2. what effect size that design can detect at 80% power;
3. how many tasks / repeats are needed to detect the effect MSH claims.

Everything here is CPU-only and works on already-collected per-task scores, so
a design can be re-estimated from stored manifests without rerunning AppWorld.

Why repeats matter: on the A-line pilot the paired discordance of two
identical models on the same 30 dev_sel tasks was ~0.37, and the observed
seed-to-seed spread of theta0 (13/17/17 of 30) explains essentially all of it.
That means the dominant variance component is *sampling* noise, not task
heterogeneity, so averaging ``k`` rollouts per task is a far cheaper lever than
adding tasks.  ``decompose_variance`` makes that assumption checkable instead
of implicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist, mean, variance

_NORM = NormalDist()


def _z(p: float) -> float:
    return _NORM.inv_cdf(p)


def mde_from_se(se: float, alpha: float = 0.05, power: float = 0.8,
                two_sided: bool = True) -> float:
    """Minimum detectable effect for a normal approximation."""
    if se <= 0:
        return 0.0
    z_a = _z(1 - alpha / 2) if two_sided else _z(1 - alpha)
    return (z_a + _z(power)) * se


def paired_se_binary(discordance: float, n_tasks: int, repeats: int = 1,
                     design_effect: float = 1.0) -> float:
    """SE of a paired difference of binary outcomes.

    ``discordance`` is P(the two arms disagree on a task) measured at one
    rollout per task.  With ``repeats`` independent rollouts per task and
    per-task averaging, the sampling part of the discordance shrinks by
    ``1/repeats``; ``design_effect`` (>1) inflates the SE for clustering by
    scenario/family when a cluster bootstrap is not used explicitly.
    """
    if n_tasks <= 0 or repeats <= 0:
        raise ValueError("n_tasks and repeats must be positive")
    d = min(max(float(discordance), 0.0), 1.0)
    return (d / (n_tasks * repeats)) ** 0.5 * (design_effect ** 0.5)


def required_tasks(discordance: float, target_delta: float, repeats: int = 1,
                   alpha: float = 0.05, power: float = 0.8,
                   design_effect: float = 1.0) -> int:
    """Number of paired tasks needed to detect ``target_delta``."""
    if target_delta <= 0:
        raise ValueError("target_delta must be positive")
    z = (_z(1 - alpha / 2) + _z(power))
    n = discordance * design_effect * (z / target_delta) ** 2 / max(repeats, 1)
    return int(-(-n // 1))  # ceil


def required_repeats(discordance: float, target_delta: float, n_tasks: int,
                     alpha: float = 0.05, power: float = 0.8,
                     design_effect: float = 1.0) -> int:
    """Repeats per task needed at a fixed task count (>= 1)."""
    if n_tasks <= 0:
        raise ValueError("n_tasks must be positive")
    z = (_z(1 - alpha / 2) + _z(power))
    k = discordance * design_effect * (z / target_delta) ** 2 / n_tasks
    return max(1, int(-(-k // 1)))


@dataclass
class VarianceDecomposition:
    """Split the per-task paired variance into sampling and task components."""

    n_tasks: int
    repeats: int
    sampling_var: float
    task_var: float
    total_var: float
    sampling_share: float


def decompose_variance(repeat_scores_a: list[list[float]],
                       repeat_scores_b: list[list[float]]) -> VarianceDecomposition:
    """Estimate how much of the paired variance repeats can remove.

    ``repeat_scores_*[i]`` holds the ``k`` per-rollout scores of task ``i`` for
    that arm.  The within-task variance across repeats is the sampling
    component; the between-task variance of the per-task mean difference is the
    task component that repeats cannot remove.
    """
    if len(repeat_scores_a) != len(repeat_scores_b) or not repeat_scores_a:
        raise ValueError("need equal, non-empty per-task repeat lists")
    within: list[float] = []
    task_diffs: list[float] = []
    for ra, rb in zip(repeat_scores_a, repeat_scores_b):
        if len(ra) != len(rb) or len(ra) < 2:
            raise ValueError("each task needs >=2 repeats in both arms")
        for r in (ra, rb):
            within.append(variance(r))
        task_diffs.append(mean(ra) - mean(rb))
    sampling = mean(within) if within else 0.0
    # A per-task mean over k repeats carries sampling_var/k of the within-task
    # variance; the observed between-task spread therefore contains it once.
    task = max(variance(task_diffs) - sampling / len(repeat_scores_a[0]), 0.0) \
        if len(task_diffs) > 1 else 0.0
    total = sampling + task
    return VarianceDecomposition(
        n_tasks=len(task_diffs), repeats=len(repeat_scores_a[0]),
        sampling_var=sampling, task_var=task, total_var=total,
        sampling_share=(sampling / total) if total > 0 else 0.0,
    )


def design_table(discordance: float, n_tasks_options: list[int],
                 repeat_options: list[int], alpha: float = 0.05, power: float = 0.8,
                 design_effect: float = 1.0) -> list[dict]:
    """SE / MDE / required repeats for a grid of designs (protocol table)."""
    rows = []
    for n in n_tasks_options:
        for k in repeat_options:
            se = paired_se_binary(discordance, n, k, design_effect)
            rows.append({
                "n_tasks": n,
                "repeats": k,
                "rollouts": n * k,
                "se": round(se, 4),
                "mde": round(mde_from_se(se, alpha, power), 4),
            })
    return rows


def noise_report(per_task_rates: dict[str, float], groups: dict[str, str] | None = None,
                 reference_rates: dict[str, float] | None = None,
                 alpha: float = 0.05, power: float = 0.8) -> dict:
    """Summarise a finished evaluation: dispersion, clusters, implied MDE.

    With ``reference_rates`` (another arm on the same tasks) the report uses the
    paired differences; otherwise it falls back to the unpaired spread, which is
    an upper bound on the paired SE.  Clusters default to the AppWorld scenario
    prefix; pass ``groups={task_id: task_id}`` to disable clustering.
    """
    ids = sorted(per_task_rates)
    if not ids:
        raise ValueError("no tasks to report")
    if reference_rates is not None:
        common = [t for t in ids if t in reference_rates]
        diffs = [per_task_rates[t] - reference_rates[t] for t in common]
        paired = True
    else:
        common = ids
        diffs = [per_task_rates[t] for t in common]
        paired = False
    n = len(diffs)
    sd = (variance(diffs) ** 0.5) if n > 1 else 0.0
    se_unclustered = sd / (n ** 0.5) if n else 0.0
    out = {
        "n_tasks": n,
        "paired": paired,
        "mean": round(mean(diffs), 4) if diffs else 0.0,
        "sd": round(sd, 4),
        "se_unclustered": round(se_unclustered, 4),
        "mde_unclustered": round(mde_from_se(se_unclustered, alpha, power), 4),
    }
    if groups is None:
        labels = [t.rsplit("_", 1)[0] for t in common]
    else:
        labels = [str(groups.get(t, t.rsplit("_", 1)[0])) for t in common]
    buckets: dict[str, list[float]] = {}
    for lab, d in zip(labels, diffs):
        buckets.setdefault(lab, []).append(d)
    cluster_means = [mean(v) for v in buckets.values()]
    n_c = len(cluster_means)
    out["n_clusters"] = n_c
    if n_c > 1:
        se_c = (variance(cluster_means) ** 0.5) / (n_c ** 0.5)
        out["se_clustered"] = round(se_c, 4)
        out["mde_clustered"] = round(mde_from_se(se_c, alpha, power), 4)
        out["design_effect"] = round((se_c / se_unclustered) ** 2, 3) if se_unclustered else None
    return out
