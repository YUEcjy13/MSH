"""Routing baselines for RQ2 (v0.3.1 §5.2).

The profile stores per-cluster evidence; these functions only assign a route.
``route_ours`` uses the measured kappa / deployability / externalization gain;
the others are fair baselines that use the same profile but ignore one or more
signals.
"""

from __future__ import annotations

import random

from msh.profile import HelpProfile

VALID_ROUTES = ("internalize", "externalize", "defer")


def _set_all(profile: HelpProfile, route: str) -> dict[str, str]:
    if route not in VALID_ROUTES:
        raise ValueError(route)
    for c in profile.clusters.values():
        c.route = route
    return {name: c.route for name, c in profile.clusters.items()}


def route_all_internalize(profile: HelpProfile) -> dict[str, str]:
    return _set_all(profile, "internalize")


def route_all_externalize(profile: HelpProfile) -> dict[str, str]:
    return _set_all(profile, "externalize")


def route_random(profile: HelpProfile, seed: int = 20261214) -> dict[str, str]:
    rng = random.Random(seed)
    for c in profile.clusters.values():
        c.route = rng.choice(VALID_ROUTES)
    return {name: c.route for name, c in profile.clusters.items()}


def route_ours(profile: HelpProfile, kappa_max: float, deployability=None, ext_gain=None) -> dict[str, str]:
    if deployability is None:
        return profile.route(kappa_max=kappa_max, ext_gain=ext_gain)
    return profile.route(kappa_max=kappa_max, deployability=deployability, ext_gain=ext_gain)


def route_fault_side(profile: HelpProfile, fault_side: dict[str, str]) -> dict[str, str]:
    """Model or Harness? style: MODEL -> internalize, HARNESS/TOOL -> externalize.

    ``fault_side`` maps cluster name to ``MODEL`` / ``HARNESS`` / ``TOOL`` /
    ``ENV`` / ``UNKNOWN``. This ignores whether the model can actually learn
    the cluster; that is the point of the baseline.
    """
    for name, c in profile.clusters.items():
        side = str(fault_side.get(name, "UNKNOWN")).upper()
        if side == "MODEL":
            c.route = "internalize"
        elif side in ("HARNESS", "TOOL", "ENV"):
            c.route = "externalize"
        else:
            c.route = "defer"
    return {name: c.route for name, c in profile.clusters.items()}


def route_cove(profile: HelpProfile, decisions: dict[str, str]) -> dict[str, str]:
    """COVE-style judge output; ``decisions`` is already parsed.

    Accepted values: internalize / externalize / both / defer. ``both`` is
    represented as "externalize" for the first round (the component is added
    while the model is also trained); the caller should record the difference.
    """
    for name, c in profile.clusters.items():
        d = str(decisions.get(name, "defer")).lower()
        if d in ("internalize", "parametric", "parametric_candidate"):
            c.route = "internalize"
        elif d in ("externalize", "harness", "harness_only", "both", "hybrid"):
            c.route = "externalize"
        else:
            c.route = "defer"
    return {name: c.route for name, c in profile.clusters.items()}
