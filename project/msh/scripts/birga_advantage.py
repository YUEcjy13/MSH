"""Five advantage arms for Bi-RGA (work order 2027-01-02, item 3).

Input is a list of rollouts, one dict per trajectory::

    {"reward": 0/1, "turns": [{"role": "err"|"rec"|"norm", "ntok": int}, ...]}

Output is the same structure with ``adv`` (per turn, token-weighted) filled in.

Arms
  vanilla       A_i = (R_i - mu_G) / sd_G, every turn of the trajectory.
  tacaAP        TACA's advantage projection: shift the group's *err* (tool-call
                analogue) block uniformly so its token mean is >= 0.
  biGroup       Bilateral: same shift on err (mean <= 0) and on rec (mean >= 0).
  biTraj        Per trajectory, since every token of a rollout shares A_i:
                err := min(A_i, 0), rec := max(A_i, 0).  No hyper-parameters.
  scaleMatched  Control for "this is just a smaller learning rate": multiply every
                advantage by gamma_t = sum|A^biTraj| / sum|A| computed **on this
                arm's own batch** (never read from the biTraj run), and record it.

Why gamma matters: biTraj only ever removes gradient mass (both directions push
towards zero), so without this control a reviewer can attribute any gain to a
lower effective step size.  gamma is logged every step; gamma -> 1 means the
control degenerates into vanilla and the comparison is void.
"""
from __future__ import annotations

import math
from typing import Any

ARMS = ("vanilla", "tacaAP", "biGroup", "biTraj", "scaleMatched")


def group_normalise(rewards):
    mu = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
    return [(r - mu) / sd if sd > 0 else 0.0 for r in rewards]


def _role_mass(turns, role):
    return [t["ntok"] for t in turns if t["role"] == role]


def _group_role_mean(group, role):
    tot = sum(t["ntok"] for r in group for t in r["turns"] if t["role"] == role)
    if tot == 0:
        return None
    acc = sum(t["adv"] * t["ntok"] for r in group for t in r["turns"] if t["role"] == role)
    return acc / tot


def _shift(group, role, direction):
    """Uniformly shift every token of ``role`` so its group mean is 0 or better.

    direction == "down": only when the mean is positive (err side).
    direction == "up":   only when the mean is negative (rec side).
    """
    m = _group_role_mean(group, role)
    if m is None:
        return 0.0
    if direction == "down" and m > 0:
        delta = -m
    elif direction == "up" and m < 0:
        delta = -m
    else:
        return 0.0
    for r in group:
        for t in r["turns"]:
            if t["role"] == role:
                t["adv"] += delta
    return delta


def apply_arm(rollouts, g, arm):
    """Fill ``adv`` in place for one arm and return the diagnostics dict."""
    assert arm in ARMS, arm
    groups = [rollouts[i:i + g] for i in range(0, len(rollouts), g)]
    for grp in groups:
        advs = group_normalise([r["reward"] for r in grp])
        for r, a in zip(grp, advs):
            r["base_adv"] = a
            for t in r["turns"]:
                t["adv"] = a

    info: dict[str, Any] = {"arm": arm, "gamma": None, "shifts": []}

    if arm in ("tacaAP", "biGroup"):
        for grp in groups:
            info["shifts"].append({"err": _shift(grp, "err", "down")})
            if arm == "biGroup":
                info["shifts"][-1]["rec"] = _shift(grp, "rec", "up")
    elif arm == "biTraj":
        for r in rollouts:
            a = r["base_adv"]
            for t in r["turns"]:
                if t["role"] == "err":
                    t["adv"] = min(a, 0.0)
                elif t["role"] == "rec":
                    t["adv"] = max(a, 0.0)
                else:
                    t["adv"] = a
    elif arm == "scaleMatched":
        num = den = 0.0
        for r in rollouts:
            a = r["base_adv"]
            for t in r["turns"]:
                den += abs(a) * t["ntok"]
                if t["role"] == "err":
                    num += abs(min(a, 0.0)) * t["ntok"]
                elif t["role"] == "rec":
                    num += abs(max(a, 0.0)) * t["ntok"]
                else:
                    num += abs(a) * t["ntok"]
        gamma = (num / den) if den > 0 else 1.0
        info["gamma"] = gamma
        for r in rollouts:
            for t in r["turns"]:
                t["adv"] = t["adv"] * gamma

    info["removed_mass_share"] = _removed_share(rollouts)
    return info


def _removed_share(rollouts):
    """Fraction of |A|*ntok that the arm zeroes out relative to vanilla."""
    tot = rem = 0.0
    for r in rollouts:
        a = r["base_adv"]
        for t in r["turns"]:
            tot += abs(a) * t["ntok"]
            rem += (abs(a) - abs(t["adv"])) * t["ntok"]
    return rem / tot if tot else 0.0


def role_means(rollouts, role, won=None):
    vals, w = [], 0
    for r in rollouts:
        if won is not None and (r["reward"] > 0) != won:
            continue
        for t in r["turns"]:
            if t["role"] == role:
                vals.append(t["adv"] * t["ntok"])
                w += t["ntok"]
    return (sum(vals) / w) if w else None
