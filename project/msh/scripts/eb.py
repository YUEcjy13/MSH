"""Empirical-Bayes shrinkage for module 1 (work order 2027-01-13 P0-1).

The fixed baseline shrink ``mu_S = (|S| mu_S + eta mu_G) / (|S| + eta)`` moves the
advantage of stratum S by ``w (mu_S - mu_G) / sigma`` with ``w = |S|/(|S| + eta)``.
Empirical Bayes sets that weight directly,

    w = tau^2 / (tau^2 + v),      v = Var(mean(R in S)) = p(1-p)/|S|,

so ``eta_EB = |S| (1 - w) / w``.  We implement the *property* (the weight), not the
closed form for eta: work order 2027-01-13 §2.1 shows the latter is easy to get
wrong by a factor |S|.

Two implementation choices that the simulation in ``eb_sim.py`` forces:

* ``v`` must be estimated **unbiasedly** as ``m(1-m)/(|S|-1)``.  The plug-in
  ``m(1-m)/|S|`` is smaller in expectation by ``(|S|-1)/|S|``, which biases tau^2
  upward: at dR = 0 EB then keeps ~21% weight and fits noise instead of closing.
* ``tau^2`` is pooled over a sliding window of the last K steps (80 groups at
  K=5).  A single 16-group batch cannot separate dR = 0 from dR = 10pp: the
  switch-off rate is 51-55% vs 30-46% (see ``runs/hijack_rl/eb_fnr.json``).
"""
from __future__ import annotations


def batch_stats(rollouts, g):
    """Per-group (d, v) for the two strata of every G-group.

    ``d`` is the raw success-rate gap (hinted - clean); ``v`` is the unbiased
    variance of that difference under independent Bernoulli draws.
    """
    out = []
    for i in range(0, len(rollouts), g):
        grp = rollouts[i:i + g]
        h = [r["reward"] for r in grp if r.get("hinted")]
        c = [r["reward"] for r in grp if not r.get("hinted")]
        if not h or not c:
            continue
        mh, mc = sum(h) / len(h), sum(c) / len(c)
        vh = mh * (1 - mh) / (len(h) - 1) if len(h) > 1 else 0.0
        vc = mc * (1 - mc) / (len(c) - 1) if len(c) > 1 else 0.0
        out.append({"d": mh - mc, "v": vh + vc})
    return out


def window_tau2(window):
    """Method-of-moments tau^2 over a window of (d, v) pairs, floored at 0."""
    if not window:
        return 0.0, 0.0
    d2 = sum(s["d"] ** 2 for s in window) / len(window)
    vb = sum(s["v"] for s in window) / len(window)
    return max(0.0, d2 - vb), vb


def eb_weight(tau2, v_bar):
    """Shrinkage weight tau^2 / (tau^2 + v); 0 when tau^2 collapses."""
    return 0.0 if tau2 <= 0 else tau2 / (tau2 + v_bar)


def eta_from_weight(w, s_size):
    """Inverse mapping, only for logging / comparison against fixed eta."""
    return float("inf") if w <= 0 else s_size * (1 - w) / w


def shrink_baselines(group, weight):
    """Baselines with mu_S pulled towards mu_G by exactly ``weight``."""
    R = [r["reward"] for r in group]
    mu_g = sum(R) / len(R)
    out = {}
    for key in (True, False):
        S = [r["reward"] for r in group if bool(r.get("hinted")) == key]
        out[key] = mu_g if not S else mu_g + weight * (sum(S) / len(S) - mu_g)
    return out, mu_g
