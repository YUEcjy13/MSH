"""A small GEPA-style search core adapted to MSH candidates.

Borrowed design points from ``gepa-ai/gepa``:
  * a candidate is a mapping component-name -> text;
  * an adapter evaluates candidates and builds a reflective dataset;
  * proposals change a subset of components;
  * a Pareto archive keeps candidates that are best on some instances;
  * acceptance uses paired instance scores, not a single aggregate.

It is intentionally not a global prompt optimizer.  MSH supplies candidates
that are already constrained by cluster evidence / harness schema, and uses
this engine only for structural components and teaching templates.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Protocol

from msh.budget import CostLedger


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 2000,
                        seed: int = 20261214,
                        groups: list[str] | None = None) -> tuple[float, list[float]]:
    """Mean(a-b) and its 95% percentile CI, paired by index.

    ``groups`` (same length as ``a``) switches the resampling unit from the
    individual pair to the whole group: all pairs sharing a group label are
    resampled together.  MSH acceptance tests must pass the scenario/family
    label here, because tasks from the same scenario are strongly correlated
    and an index-level bootstrap understates the interval width.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs equal, non-empty lists")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    if groups is None:
        n = len(diffs)
        boot = []
        for _ in range(n_boot):
            boot.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    else:
        if len(groups) != len(diffs):
            raise ValueError("groups must be the same length as the score lists")
        buckets: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            buckets.setdefault(str(g), []).append(i)
        keys = sorted(buckets)
        if len(keys) < 2:
            raise ValueError("cluster bootstrap needs at least two groups")
        boot = []
        for _ in range(n_boot):
            picked = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
            idx = [i for k in picked for i in buckets[k]]
            boot.append(sum(diffs[i] for i in idx) / len(idx))
    boot.sort()
    lo = boot[int(0.025 * (n_boot - 1))]
    hi = boot[int(0.975 * (n_boot - 1))]
    return mean(diffs), [lo, hi]


def bootstrap_report(a: list[float], b: list[float], groups: list[str] | None = None,
                     n_boot: int = 2000, seed: int = 20261214) -> dict:
    """Paired delta with CI, bootstrap SE, one-sided p and sample sizes.

    ``p_one_sided`` is the bootstrap probability that the resampled mean
    difference is <= 0, i.e. the evidence against "no improvement".
    """
    delta, ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed, groups=groups)
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    if groups is None:
        n = len(diffs)
        draws = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
        n_clusters = n
    else:
        buckets: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            buckets.setdefault(str(g), []).append(i)
        keys = sorted(buckets)
        draws = []
        for _ in range(n_boot):
            picked = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
            idx = [i for k in picked for i in buckets[k]]
            draws.append(sum(diffs[i] for i in idx) / len(idx))
        n_clusters = len(keys)
    se = (sum((d - delta) ** 2 for d in draws) / max(len(draws) - 1, 1)) ** 0.5
    p_one_sided = sum(1 for d in draws if d <= 0.0) / len(draws)
    return {"delta": delta, "ci95": ci, "se": se, "p_one_sided": p_one_sided,
            "n": len(diffs), "n_clusters": n_clusters,
            "resample_unit": "group" if groups is not None else "pair"}



@dataclass
class Candidate:
    id: str
    values: dict[str, str]
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(id=d["id"], values=dict(d.get("values", {})), meta=dict(d.get("meta", {})))


@dataclass
class EvalBatch:
    scores: list[float]
    outputs: list = field(default_factory=list)
    trajectories: list = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    ids: list[str] = field(default_factory=list)

    def mean(self) -> float:
        return mean(self.scores) if self.scores else 0.0


class SearchAdapter(Protocol):
    def evaluate(self, candidate: Candidate, items: list) -> EvalBatch: ...
    def reflective_dataset(self, candidate: Candidate, batch: EvalBatch,
                           keys: list[str]) -> list[dict]: ...
    def propose(self, candidate: Candidate, reflective: list[dict], keys: list[str],
                metadata: dict | None = None) -> dict[str, str]: ...


class ParetoArchive:
    """Keep candidates that are not dominated on the evaluation instances."""

    def __init__(self):
        self.candidates: dict[str, Candidate] = {}
        self.scores: dict[str, list[float]] = {}

    def add(self, candidate: Candidate, batch: EvalBatch) -> None:
        self.candidates[candidate.id] = candidate
        self.scores[candidate.id] = list(batch.scores)

    def _dominates(self, a: list[float], b: list[float]) -> bool:
        if len(a) != len(b):
            return False
        return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

    def frontier(self) -> list[str]:
        ids = list(self.candidates)
        out = []
        for i in ids:
            if not any(self._dominates(self.scores[j], self.scores[i]) for j in ids if j != i):
                out.append(i)
        return out

    def select_parent(self, rng: random.Random) -> Candidate:
        if not self.candidates:
            raise ValueError("empty archive")
        front = self.frontier() or list(self.candidates)
        # GEPA-like: weight by how many instances this candidate is (one of) the best.
        wins = []
        n = len(next(iter(self.scores.values())))
        for i in front:
            s = self.scores[i]
            w = sum(1 for t in range(n) if s[t] >= max(self.scores[j][t] for j in front))
            wins.append(max(w, 1))
        return self.candidates[rng.choices(front, weights=wins, k=1)[0]]

    def best(self) -> Candidate:
        if not self.candidates:
            raise ValueError("empty archive")
        return self.candidates[max(self.candidates, key=lambda i: mean(self.scores[i]))]


@dataclass
class SearchRecord:
    iteration: int
    parent: str
    child: str
    accepted: bool
    parent_score: float
    child_score: float
    delta_ci: list[float]
    reason: str


@dataclass
class SearchResult:
    best: Candidate
    archive: ParetoArchive
    records: list[SearchRecord]
    batch: EvalBatch
    cost: dict = field(default_factory=dict)


class SearchEngine:
    """Full-evaluation GEPA-style loop; small enough to test on CPU.

    Each proposal is evaluated on the same item list and accepted only when the
    paired bootstrap lower bound exceeds ``min_gain`` and the schema check
    passes.  The full set is used for clarity; a later minibatch variant can be
    layered on without changing the adapter API.
    """

    def __init__(self, adapter: SearchAdapter, keys: list[str], max_evals: int = 20,
                 min_gain: float = 0.0, seed: int = 20261214,
                 cost_ledger: CostLedger | None = None, arm: str = "search"):
        self.adapter = adapter
        self.keys = keys
        self.max_evals = max_evals
        self.min_gain = min_gain
        self.rng = random.Random(seed)
        self.cost_ledger = cost_ledger
        self.arm = arm

    def run(self, seed_candidate: Candidate, items: list) -> SearchResult:
        archive = ParetoArchive()
        records: list[SearchRecord] = []
        evals = 0

        def evaluate(c: Candidate) -> EvalBatch:
            nonlocal evals
            batch = self.adapter.evaluate(c, items)
            evals += 1
            if self.cost_ledger is not None:
                self.cost_ledger.add(arm=self.arm, tag="search", wall_seconds=float(batch.cost.get("wall_seconds", 0.0)))
            return batch

        seed_batch = evaluate(seed_candidate)
        archive.add(seed_candidate, seed_batch)
        best_batch = seed_batch
        while evals < self.max_evals:
            parent = archive.select_parent(self.rng)
            parent_batch = evaluate(parent)
            reflective = self.adapter.reflective_dataset(parent, parent_batch, self.keys)
            new_values = self.adapter.propose(parent, reflective, self.keys,
                                              metadata={"iteration": evals, "parent": parent.id})
            if not new_values:
                records.append(SearchRecord(evals, parent.id, "", False,
                                            parent_batch.mean(), parent_batch.mean(), [0.0, 0.0], "empty_proposal"))
                continue
            values = dict(parent.values)
            values.update(new_values)
            child = Candidate(id=f"{parent.id}-p{evals}", values=values, meta={"parent": parent.id})
            child_batch = evaluate(child)
            delta, ci = paired_bootstrap_ci(child_batch.scores, parent_batch.scores, seed=20261214 + evals)
            accepted = ci[0] > self.min_gain
            records.append(SearchRecord(evals, parent.id, child.id, accepted,
                                        parent_batch.mean(), child_batch.mean(), ci,
                                        "accepted" if accepted else "ci_not_positive"))
            if accepted:
                archive.add(child, child_batch)
                if mean(child_batch.scores) >= mean(best_batch.scores):
                    best_batch = child_batch
        best = archive.best()
        return SearchResult(best=best, archive=archive, records=records, batch=best_batch,
                            cost={"evals": evals})
