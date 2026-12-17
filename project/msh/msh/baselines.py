"""Baseline registry for P2/P3/P4 (full-framework design §2 step 8).

The registry is deliberately data-only: experiment runners read a spec and
instantiate the existing components. This keeps baseline definitions auditable
and prevents each runner from inventing slightly different settings.

Families:
  * ``repair``  — one failure-repair arm (fixed levels, random, selection
                  signals, PSP-SFT, Harness-Zero, MSH);
  * ``routing`` — one cluster-routing rule (reuses ``msh.routing``);
  * ``system``  — one P4 co-evolution arm (model-only / harness-only /
                  alternating / MSH).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

from msh import routing


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    family: str
    description: str
    params: dict = field(default_factory=dict)
    runner: str = ""
    source: str = "paper"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _r(name, family, description, params=None, runner="repair_demo", source="paper", notes=""):
    return BaselineSpec(name, family, description, params or {}, runner, source, notes)


REPAIR_BASELINES: dict[str, BaselineSpec] = {
    "h0": _r("h0", "repair", "No repair; canonical H0 student and failures.",
             runner="none", source="control"),
    "expert_imitation": _r(
        "expert_imitation", "repair",
        "Full expert imitation: SFT on complete teacher trajectories (canonical warm-start).",
        runner="warmstart", source="negative_control"),
    "fixed_L0": _r("fixed_L0", "repair", "Only L0 resampling.", {"fixed_level": 0}),
    "fixed_L1": _r("fixed_L1", "repair", "Only L1 outcome hint (AHEAD-hint core).", {"fixed_level": 1}),
    "fixed_L2": _r("fixed_L2", "repair", "Only L2 constraint hint.", {"fixed_level": 2}),
    "fixed_L3": _r("fixed_L3", "repair", "Only L3 mechanism hint.", {"fixed_level": 3}),
    "fixed_L4": _r("fixed_L4", "repair", "Only L4 teacher action (CausalFlow-L4 core).", {"fixed_level": 4}),
    "ahead_hint": _r("ahead_hint", "repair", "AHEAD-style error-step hint + resample.",
                     {"fixed_level": 1}, notes="core-mechanism reproduction"),
    "causalflow_L4": _r("causalflow_L4", "repair",
                        "CausalFlow-style counterfactual location + teacher replacement.",
                        {"fixed_level": 4}, notes="minimal lexical edit not separately enforced"),
    "random_level": _r("random_level", "repair", "Uniform random help level, no selection.",
                       {"random_level": True}),
    "select_dependence": _r("select_dependence", "repair",
                            "Choose accepted level by dependence (HiLL/AHEAD-like likelihood ratio).",
                            {"selection": "dependence"}),
    "select_rarity": _r("select_rarity", "repair", "Choose accepted level by rarity.",
                        {"selection": "rarity"}),
    "select_level": _r("select_level", "repair", "Choose the lowest accepted level.",
                       {"selection": "level"}),
    "msh": _r("msh", "repair", "Full ladder + min-kappa selection (ours).",
              {"selection": "kappa"}),
    "rejection_L0": _r("rejection_L0", "repair",
                       "Rejection-sampling SFT using only L0 repaired trajectories.",
                       {"fixed_level": 0}, runner="rejection_sft"),
    "psp_sft": _r("psp_sft", "repair", "PSP-SFT: task-level privileged instruction retained in SFT.",
                  runner="collect_psp"),
    "harness_zero": _r("harness_zero", "repair",
                       "Harness-Zero core: per-step PASS/REPLACE reviewer, reviewed SFT.",
                       runner="collect_hz"),
}


def _route(name: str, fn: Callable, description: str) -> BaselineSpec:
    return BaselineSpec(name, "routing", description, {"fn": fn.__name__}, runner="profile.route")


ROUTING_BASELINES: dict[str, BaselineSpec] = {
    "all_internalize": _route("all_internalize", routing.route_all_internalize,
                              "Route every cluster to internalize."),
    "all_externalize": _route("all_externalize", routing.route_all_externalize,
                              "Route every cluster to externalize."),
    "random": _route("random", routing.route_random, "Uniform random route."),
    "fault_side": _route("fault_side", routing.route_fault_side,
                         "Model-or-Harness fault side decides the route."),
    "cove": _route("cove", routing.route_cove, "COVE-style judge decision."),
    "ours": _route("ours", routing.route_ours,
                   "Measured kappa + deployability + externalization gain."),
}


SYSTEM_BASELINES: dict[str, BaselineSpec] = {
    "model_only": _r("model_only", "system", "Rejection-sampling/model updates only; H frozen at H0.",
                     runner="round", source="ablation"),
    "harness_only": _r("harness_only", "system", "Harness search only; theta frozen.",
                       runner="round", source="ablation"),
    "alternating": _r("alternating", "system", "Self-HPO-style alternating model/harness updates.",
                      runner="round", source="baseline"),
    "ours": _r("ours", "system", "Shared-profile three-party co-evolution.",
               runner="round", source="ours"),
}


FAMILIES = {
    "repair": REPAIR_BASELINES,
    "routing": ROUTING_BASELINES,
    "system": SYSTEM_BASELINES,
}


def names(family: str | None = None) -> list[str]:
    if family is None:
        return sorted({k for f in FAMILIES.values() for k in f})
    return sorted(FAMILIES[family])


def get(name: str) -> BaselineSpec:
    for family in FAMILIES.values():
        if name in family:
            return family[name]
    raise KeyError(f"unknown baseline {name!r}; known: {names()}")


def repair_kwargs(name: str) -> dict:
    """Keyword args accepted by ``Repairer``/``repair_demo`` for a repair arm."""
    spec = get(name)
    if spec.family != "repair":
        raise ValueError(f"{name} is a {spec.family} baseline, not a repair arm")
    return dict(spec.params)


def routing_fn(name: str):
    spec = get(name)
    if spec.family != "routing":
        raise ValueError(f"{name} is a {spec.family} baseline, not a routing rule")
    return getattr(routing, spec.params["fn"])


def registry() -> dict:
    return {family: {name: spec.to_dict() for name, spec in items.items()}
            for family, items in FAMILIES.items()}
