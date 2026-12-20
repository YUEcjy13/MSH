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
    """D1 information-source rule (strict version, kept for compatibility).

    L1 depends on the counterfactual verdict and L4 is a task-specific action,
    so neither can be deployed. L2 uses only the instruction/API docs and is
    deployable. L3 reads the reference solution; it becomes deployable only
    after being generalised into a rule (D2), so D1 treats it as not deployable.
    """
    return bool(levels) and all(level == 2 for level in levels)


def deployable_d1_ratio(levels: list[int], min_share: float = 0.5,
                        forbidden: tuple[int, ...] = (1, 3, 4)) -> bool:
    """D1 with a share threshold instead of a universal quantifier.

    The strict rule rejects a whole cluster as soon as one state was repaired at
    a non-deployable level, which made externalization impossible in practice
    (L0 repairs are common and L3 is the usual high-kappa rung).  A cluster is
    deployable when at least ``min_share`` of its repairs used L2 and none used
    a forbidden level.
    """
    if not levels:
        return False
    if any(level in forbidden for level in levels):
        return False
    return sum(1 for level in levels if level == 2) / len(levels) >= min_share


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

    def route(self, kappa_max: float, deployability=deployable_d1, ext_gain=None,
              allow_unmeasured_externalize: bool = False,
              keep_deployable: bool = False) -> dict[str, str]:
        """Apply §5.2. A cluster is internalized if kappa_bar <= kappa_max;
        otherwise externalized only if deployable and the externalization gain
        is positive (prefer the lower confidence bound when available).

        ``allow_unmeasured_externalize`` must be set explicitly to route a
        deployable cluster to externalization before its gain has been
        measured; the default follows §5.2 and defers instead, so that an
        unmeasured candidate is never presented as an accepted component.
        ``keep_deployable`` preserves a ``deployable`` value written by a D2-D4
        audit instead of recomputing D1 over it.
        """
        out = {}
        for name, c in self.clusters.items():
            if not keep_deployable or c.deployable is None:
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
            elif c.deployable and gain_ok:
                c.route = "externalize"
            elif c.deployable and allow_unmeasured_externalize:
                c.route = "externalize"
            else:
                c.route = "defer"
            out[name] = c.route
        return out

    def state_routes(self, repairs: list[dict], kappa_max: float,
                     kappa_metric: str = "per_token",
                     externalize_above: float | None = None,
                     n_min: int = 3) -> dict[str, str]:
        """Per-state routing, independent of the clustering.

        Cluster-level routing needs ``n_min`` states per cluster and averages
        kappa, which is the right granularity for deciding what a *harness
        component* should cover but far too coarse for deciding which repaired
        states may enter SFT: with a 24-state panel spread over ~10 clusters the
        cluster route leaves almost no training data.  A state is internalizable
        when its own minimal kappa is at most ``kappa_max``.

        ``kappa_metric="total"`` uses the **sequence-level** kappa, the quantity
        that governs whether the student can emit the action at all
        (``p_emit = exp(-kappa_total)``).  P0-4 measured 8 of 17 msh records with
        per-token kappa 0.9-1.6 but kappa_total 292-810, i.e. actions that can
        never be emitted.

        ``externalize_above`` routes the states that cannot be internalised to
        the harness instead of deferring them, provided their **coarse** class
        (``msh.taxonomy``) has at least ``n_min`` states -- with the locator's
        free-form categories no class ever reached ``n_min``, which is why no
        component was ever proposed.  Small kappa and large kappa are the two
        sides of the feasible region: small kappa means the student already
        solves the state (little to gain), large kappa means SFT cannot help but
        a deployable rule can.
        """
        from msh.taxonomy import coarse_category

        counts: dict[str, int] = {}
        for d in repairs:
            key = coarse_category(d.get("category"))
            counts[key] = counts.get(key, 0) + 1

        out: dict[str, str] = {}
        for d in repairs:
            tid = str(d.get("task_id", ""))
            if d.get("status") != "repaired":
                out[tid] = "defer"
                continue
            level = d.get("chosen_level")
            lr = next((x for x in d.get("levels", []) or [] if x.get("level") == level), None)
            kappa = None
            if lr:
                k = lr.get("kappa") if isinstance(lr.get("kappa"), dict) else {}
                if kappa_metric == "total":
                    if k.get("kappa") is not None:
                        kappa = float(k["kappa"])
                    elif lr.get("kappa_per_token") is not None:
                        kappa = float(lr["kappa_per_token"]) * float(k.get("mean_tokens", 0.0) or 0.0)
                else:
                    kappa = lr.get("kappa_per_token")
                    if kappa is None and k.get("kappa") is not None:
                        kappa = float(k["kappa"]) / max(float(k.get("mean_tokens", 1.0)), 1.0)
            if kappa is not None and kappa <= kappa_max:
                out[tid] = "internalize"
            elif (externalize_above is not None and kappa is not None
                  and kappa > externalize_above
                  and counts.get(coarse_category(d.get("category")), 0) >= n_min):
                out[tid] = "externalize"
            else:
                out[tid] = "defer"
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
