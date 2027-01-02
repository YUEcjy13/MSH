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
                advantage by a **pre-registered constant** ``scale_gamma``
                (work order 2027-01-11 §2.1, gamma_ref = 1 - TIM_ref measured in
                the Step-2 smoke).  Passing ``scale_gamma=None`` falls back to the
                older per-batch gamma_t = sum|A^biTraj| / sum|A| -- that couples the
                control arm to the treatment arm's batch and MUST NOT be used for
                the 6-arm table; it survives only for reproducing old runs.

Why gamma matters: biTraj only ever removes gradient mass (both directions push
towards zero), so without this control a reviewer can attribute any gain to a
lower effective step size.  gamma is logged every step; gamma -> 1 means the
control degenerates into vanilla and the comparison is void.

Dual-axis metrics (work order 2027-01-11 Step 1).  The reference is always the
shared-baseline advantage ``A^van = (R - mu_G) / sd_G``, computed for every arm so
that all four numbers share one yardstick::

  MGM_sign  = (sum|A^van| - sum|A^final|) / sum|A^van|   [historical, token-weighted]
  MGM_mag   = sum|A^final - A^van| n_tok / sum n_tok     [mean absolute drift / token]
  TIM       = sum|A^final - A^van| n_tok / sum|A^van| n_tok
  dA_clean_assist = mean(base_adv - A^van) over clean (non-hinted) *successful*
                    trajectories -- i.e. the module-1 mechanism number (0 under
                    vanilla/biTraj, negative under plain shared baseline when the
                    hinted stratum is easier).  This is the work order's 0.0733.
  dA_clean_final  = same set, but token-weighted on the *final* advantage, so it
                    also reflects module 2 clipping err turns of a winning rollout.
"""
from __future__ import annotations

import math
from typing import Any

ARMS = ("vanilla", "tacaAP", "biGroup", "biTraj", "scaleMatched", "biStrat", "biFull",
        "biStratEB", "biFullEB")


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


def _set_vanilla_reference(groups):
    """Attach A^van to every rollout and turn (shared-baseline yardstick)."""
    for grp in groups:
        for r, a in zip(grp, group_normalise([x["reward"] for x in grp])):
            r["vanilla_adv"] = a
            for t in r["turns"]:
                t["vanilla_adv"] = a


def dual_axis(rollouts):
    """The four dual-axis numbers, all referenced to A^van."""
    tot_van = tot_flip = tot_drift = ntok = 0.0
    clean_base, clean_final, clean_van = [], [], []
    for r in rollouts:
        a_van = r.get("vanilla_adv", r["base_adv"])
        for t in r["turns"]:
            w = t["ntok"]
            tot_van += abs(a_van) * w
            tot_flip += abs(t["adv"]) * w
            tot_drift += abs(t["adv"] - a_van) * w
            ntok += w
        if (not r.get("hinted")) and r["reward"] > 0:
            clean_base.append(r["base_adv"])
            clean_final.append(sum(t["adv"] * t["ntok"] for t in r["turns"])
                               / max(sum(t["ntok"] for t in r["turns"]), 1))
            clean_van.append(a_van)
    n = len(clean_van)
    return {
        "MGM_sign": (tot_van - tot_flip) / tot_van if tot_van else None,
        "MGM_mag": tot_drift / ntok if ntok else None,
        "TIM": tot_drift / tot_van if tot_van else None,
        "dA_clean_assist": (sum(clean_base) - sum(clean_van)) / n if n else None,
        "dA_clean_final": (sum(clean_final) - sum(clean_van)) / n if n else None,
        "n_clean_success": n,
    }


def apply_arm(rollouts, g, arm, scale_gamma=None, eb_window=None, eb_max_groups=None):
    """Fill ``adv`` in place for one arm and return the diagnostics dict.

    ``scale_gamma`` is the pre-registered constant for ``scaleMatched``; it is
    the only supported mode for the 6-arm table (see module docstring).
    ``eb_window`` is a mutable list of past per-group (d, v) pairs used by the
    ``biStratEB`` / ``biFullEB`` arms; the current batch is appended to it.
    """
    assert arm in ARMS, arm
    groups = [rollouts[i:i + g] for i in range(0, len(rollouts), g)]
    _set_vanilla_reference(groups)
    stratified = arm in ("biStrat", "biFull")
    eb = arm in ("biStratEB", "biFullEB")
    eb_info = {}
    if eb:
        from scripts.eb import (batch_stats, eb_weight, eta_from_weight, shrink_baselines,
                                window_tau2)
        if eb_window is None:
            eb_window = []
        eb_window.extend(batch_stats(rollouts, g))
        cap = (eb_max_groups or 5 * max(1, len(groups)))
        if len(eb_window) > cap:                  # keep exactly the last K batches
            del eb_window[:len(eb_window) - cap]
        tau2, v_bar = window_tau2(eb_window)
        w = eb_weight(tau2, v_bar)
        eb_info = {"tau2": tau2, "eb_weight": w, "eb_groups": len(eb_window),
                   "eta_eb": eta_from_weight(w, g // 2), "v_bar": v_bar}
        for grp in groups:
            mu, mu_g = shrink_baselines(grp, w)
            R = [r["reward"] for r in grp]
            sd = (sum((x - mu_g) ** 2 for x in R) / len(R)) ** 0.5
            for r in grp:
                base = (r["reward"] - mu[bool(r.get("hinted"))]) / sd if sd > 0 else 0.0
                r["base_adv"] = base
                for t in r["turns"]:
                    t["adv"] = base
    for grp in ([] if eb else groups):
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
    elif arm in ("biTraj", "biFull", "biFullEB"):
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
        if scale_gamma is not None:
            gamma, fixed = float(scale_gamma), True
        else:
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
            gamma, fixed = ((num / den) if den > 0 else 1.0), False
        info["gamma"] = gamma
        info["gamma_fixed"] = fixed
        for r in rollouts:
            for t in r["turns"]:
                t["adv"] = t["adv"] * gamma

    info["removed_mass_share"] = _removed_share(rollouts)
    info.update(eb_info)
    info.update(dual_axis(rollouts))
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
