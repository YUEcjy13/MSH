"""Five advantage arms for Bi-RGA (work order 2027-01-02, item 3).

Input is a list of rollouts, one dict per trajectory::

    {"reward": 0/1, "turns": [{"role": "err"|"rec"|"norm", "ntok": int}, ...]}

Output is the same structure with ``adv`` (per turn, token-weighted) filled in.

Arms
  vanilla       A_i = (R_i - mu_G) / sd_G, every turn of the trajectory.
  tacaAP        TACA §4.1 Eq.(6): Z is every token that forms a tool call across
                the group's trajectories -- success turns, err turns and rec turns
                alike -- and the uniform offset b = max(-mean(Z), 0) is applied
                only at those positions.  (An earlier version restricted Z to err
                turns; that was wrong on both the sign and the scope.)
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

ARMS = ("vanilla", "tacaAP", "biGroup", "biTraj", "scaleMatched", "biStrat", "biFull")


def group_normalise(rewards):
    mu = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
    return [(r - mu) / sd if sd > 0 else 0.0 for r in rewards]


def taca_projection(group):
    """TACA Eq.(6) on one group.  Returns (b, n_tool_turns).

    Z = turns carrying a tool call.  Token weight is ``ntok_tool`` when the
    rollout recorded the <python_code> span, else the whole turn's ``ntok``
    (the documented B fallback).
    """
    Z = [t for r in group for t in r["turns"] if t.get("has_tool_call")]
    if not Z:
        return 0.0, 0
    w = lambda t: t.get("ntok_tool", t["ntok"])
    tot = sum(w(t) for t in Z)
    if tot == 0:
        return 0.0, len(Z)
    mean = sum(t["adv"] * w(t) for t in Z) / tot
    b = max(-mean, 0.0)
    for t in Z:
        t["adv"] += b
    return b, len(Z)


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


def stratified_baseline(group, eta=2.0):
    """Module 1: shrink each has_hint stratum towards the group mean.

    mu_S = (|S| * mean(R in S) + eta * mean(R in group)) / (|S| + eta)

    With eta=2 the stratum mean is pulled towards the group mean by a prior worth
    two trajectories.  When the two strata have the same mean this is a no-op --
    which is the work order's condition for module 1 only mattering once the
    scaffold really raises success (dR >= +15pp).
    """
    R = [r["reward"] for r in group]
    mu_g = sum(R) / len(R)
    out = {}
    for key in (True, False):
        S = [r["reward"] for r in group if bool(r.get("hinted")) == key]
        if not S:
            out[key] = mu_g
            continue
        mu_s = sum(S) / len(S)
        out[key] = (len(S) * mu_s + eta * mu_g) / (len(S) + eta)
    return out, mu_g


def apply_arm(rollouts, g, arm):
    """Fill ``adv`` in place for one arm and return the diagnostics dict."""
    assert arm in ARMS, arm
    groups = [rollouts[i:i + g] for i in range(0, len(rollouts), g)]
    stratified = arm in ("biStrat", "biFull")
    for grp in groups:
        if stratified:
            mu, mu_g = stratified_baseline(grp)
            R = [r["reward"] for r in grp]
            sd = (sum((x - mu_g) ** 2 for x in R) / len(R)) ** 0.5
            for r in grp:
                base = (r["reward"] - mu[bool(r.get("hinted"))]) / sd if sd > 0 else 0.0
                r["base_adv"] = base
                for t in r["turns"]:
                    t["adv"] = base
        else:
            advs = group_normalise([r["reward"] for r in grp])
            for r, a in zip(grp, advs):
                r["base_adv"] = a
                for t in r["turns"]:
                    t["adv"] = a

    info: dict[str, Any] = {"arm": arm, "gamma": None, "shifts": []}

    if arm == "tacaAP":
        tool_turns = 0
        for grp in groups:
            b, n = taca_projection(grp)
            tool_turns += n
            info["shifts"].append({"tool_b": b, "tool_turns": n})
        info["tool_turns"] = tool_turns
    elif arm == "biGroup":
        for grp in groups:
            info["shifts"].append({"err": _shift(grp, "err", "down")})
            info["shifts"][-1]["rec"] = _shift(grp, "rec", "up")
    elif arm in ("biTraj", "biFull"):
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
