"""Help profile Phi and routing (v0.3.1 §5.1–5.2, §6.2).

A profile is a table of failure clusters. Each cluster stores the raw
per-state evidence (repaired or not, level, normalized kappa, help text) and
the derived quantities used by routing:

* ``rep``  = repaired / states (any level, regardless of kappa)
* ``cov(kappa_max)`` = repaired with kappa <= kappa_max / states
* ``kappa_bar`` = mean normalized kappa over repaired states
* ``deployable`` = D1 information-source rule (D2–D4 are hooks)
* ``ext_gain`` / ``ext_gain_ci`` = externalization gain on full dev
* ``components`` = deployment-harness components associated with the cluster
* ``retention`` = behavior retention after removing the component
* ``history`` = per-round snapshots for the learning curve

The skeleton is deliberately storage-first: the three-party loop fills these
fields; routing only reads them.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from statistics import mean


@dataclass
class ClusterStats:
    cluster: str
    n_states: int = 0
    n_repaired: int = 0
    kappa_values: list[float] = field(default_factory=list)
    levels: list[int] = field(default_factory=list)
    helps: list[str] = field(default_factory=list)
    deployable: bool | None = None
    route: str = "defer"
    ext_gain: float | None = None
    ext_gain_ci: list[float] | None = None
    components: list[str] = field(default_factory=list)
    retention: float | None = None
    history: list[dict] = field(default_factory=list)

    @property
    def rep(self) -> float:
        return self.n_repaired / self.n_states if self.n_states else 0.0

    @property
    def coverage(self) -> float:
        """Backward-compatible alias for the repair rate."""
        return self.rep

    def cov(self, kappa_max: float) -> float:
        if not self.n_states:
            return 0.0
        return sum(1 for k in self.kappa_values if k <= kappa_max) / self.n_states

    @property
    def kappa_bar(self) -> float | None:
        return mean(self.kappa_values) if self.kappa_values else None

    def level_hist(self) -> dict[int, int]:
        h = defaultdict(int)
        for level in self.levels:
            h[level] += 1
        return dict(sorted(h.items()))

    def snapshot(self, round_index: int, kappa_max: float | None = None) -> None:
        """Append the current cluster state to the cross-round history."""
        self.history.append({
            "round": round_index,
            "n_states": self.n_states,
            "rep": round(self.rep, 4),
            "kappa_bar": None if self.kappa_bar is None else round(self.kappa_bar, 6),
            "cov": None if kappa_max is None else round(self.cov(kappa_max), 4),
        })


def deployable_d1(levels: list[int]) -> bool:
    """D1 information-source rule.

    L1 depends on the counterfactual verdict and L4 is a task-specific action,
    so neither can be deployed. L2 uses only the instruction/API docs and is
    deployable. L3 reads the reference solution; it becomes deployable only
    after being generalised into a rule (D2), so D1 treats it as not deployable.
    """
    return bool(levels) and all(level == 2 for level in levels)


class HelpProfile:
    def __init__(self):
        self.clusters: dict[str, ClusterStats] = {}
        self.round = 0

    def add(self, repair_json: dict) -> None:
        category = repair_json.get("category") or "unlocated"
        c = self.clusters.setdefault(category, ClusterStats(category))
        c.n_states += 1
        if repair_json.get("status") == "repaired":
            c.n_repaired += 1
            level = repair_json["chosen_level"]
            c.levels.append(level)
            lr = next((x for x in repair_json.get("levels", []) if x["level"] == level), None)
            if lr and lr.get("kappa"):
                k = lr["kappa"]
                c.kappa_values.append(k["kappa"] / max(k["mean_tokens"], 1.0))
            if lr and lr.get("help_text"):
                c.helps.append(lr["help_text"])

    def end_round(self, kappa_max: float | None = None) -> None:
        """Snapshot every cluster after a diagnostic round, then advance the round."""
        self.round += 1
        for c in self.clusters.values():
            c.snapshot(self.round, kappa_max)

    def route(self, kappa_max: float, deployability=deployable_d1, ext_gain=None) -> dict[str, str]:
        """Apply §5.2. A cluster is internalized if kappa_bar <= kappa_max;
        otherwise externalized only if deployable and the externalization gain
        is positive (prefer the lower confidence bound when available)."""
        out = {}
        for name, c in self.clusters.items():
            c.deployable = deployability(c.levels)
            kb = c.kappa_bar
            gain_known = (c.ext_gain_ci is not None or c.ext_gain is not None
                          or ext_gain is not None)
            gain_ok = False
            if c.ext_gain_ci:
                gain_ok = c.ext_gain_ci[0] > 0
            elif c.ext_gain is not None:
                gain_ok = c.ext_gain > 0
            elif ext_gain is not None:
                gain_ok = ext_gain(c) > 0
            if kb is not None and kb <= kappa_max:
                c.route = "internalize"
            elif c.deployable and (not gain_known or gain_ok):
                # Gain is measured by the component-acceptance test.  Before
                # that measurement, a deployable high-kappa cluster is a
                # candidate for externalization, not silently deferred.
                c.route = "externalize"
            else:
                c.route = "defer"
            out[name] = c.route
        return out

    def table(self, kappa_max: float | None = None) -> list[dict]:
        return [
            {
                "cluster": c.cluster,
                "n_states": c.n_states,
                "rep": round(c.rep, 4),
                "cov": None if kappa_max is None else round(c.cov(kappa_max), 4),
                "kappa_bar": None if c.kappa_bar is None else round(c.kappa_bar, 6),
                "levels": c.level_hist(),
                "deployable": c.deployable,
                "ext_gain": c.ext_gain,
                "components": c.components,
                "retention": c.retention,
                "route": c.route,
                "history": c.history,
            }
            for c in self.clusters.values()
        ]

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"round": self.round,
                       "clusters": {k: asdict(v) for k, v in self.clusters.items()}},
                      f, ensure_ascii=False, indent=1)
