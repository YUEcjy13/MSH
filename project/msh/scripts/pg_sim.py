"""Controlled policy-gradient phase diagram (work order 2027-01-15 S-2).

A tabular MDP small enough to run on CPU, but with the *structure* that matters:
a multi-turn episode where the agent can compute (tool call) or answer, and where
the scaffold changes the probability of **recovering from a failed computation**
-- never the reward directly.  The group success gap dR is therefore an emergent
quantity measured from the sampled rollouts, as the work order requires.

MDP
    state  = (turn t in 0..T-1, last computation ok/err)      -> 2T <= 10 states
    action = compute | answer
    compute: succeeds with q; a hinted trajectory that just failed recovers with
             q + lambda (1 - q) instead of q.  lambda is the *injection strength*
             we scan; the scaffold never touches the reward.
    answer:  correct with p_ok after a good computation, p_err after a bad one.

Arms
    vanilla     A = (R - mean_G) / sd_G on every turn
    biTraj      err := min(A, 0), rec := max(A, 0)      (module 2)
    biStrat     stratified baseline, fixed eta = 2      (module 1, fixed)
    biStratEB   same but with weight tau2/(tau2 + v)    (module 1, empirical Bayes)

Everything is vectorised across ``seeds`` with numpy; the G rollouts of a group are
sampled per step.  Reported: measured dR(lambda), final greedy accuracy per arm,
and the wall-clock cost so the "10 minutes" claim can be checked rather than assumed.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

TURNS = 5
S_OK, S_ERR = 0, 1
A_COMPUTE, A_ANSWER = 0, 1
N_STATES = 2 * TURNS
N_ACTIONS = 2
# The hint must be part of the observation: in the real setting the scaffold changes
# the prompt, so the policy can condition on it.  Without this the stratum carries no
# actionable information and stratification can only add noise (see E134).
N_AUG = 2 * N_STATES


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def rollout(theta, G, seeds, lam, rng, q=0.35, p_ok=0.85, p_err=0.10, lam_ok=None,
            hide_hint=False):
    """``lam_ok`` is the second half of the scaffold: a supplied intermediate also
    raises the chance the final answer is right.  Defaults to ``lam`` so one knob
    drives both channels, and dR stays an emergent quantity."""
    """Sample one group of G trajectories for every seed.

    Roles follow the trainer's definition: a failed computation is ``err``, the next
    computation after an ``err`` is ``rec``, everything else is ``norm``.
    """
    S = seeds
    if lam_ok is None:
        lam_ok = lam
    if theta.ndim == 3:                                # (S, N_STATES, N_ACTIONS)
        theta = np.broadcast_to(theta[:, None, :, :], (S, G, N_AUG, N_ACTIONS))
    # start *without* a successful computation: answering immediately must be bad,
    # otherwise the optimal policy is 'answer at turn 0' and the scaffold is moot.
    state = np.full((S, G), S_ERR, dtype=np.int64)    # t = 0, c = err
    done = np.zeros((S, G), dtype=bool)
    reward = np.zeros((S, G), dtype=np.float64)
    hinted = rng.random((S, G)) < 0.5
    states, actions, roles = [], [], []
    for t in range(TURNS):
        prev_err = (state % 2) == S_ERR
        aug = (state if hide_hint
               else hinted.astype(np.int64) * N_STATES + state)   # includes hint unless hidden
        flat = theta.reshape(S * G, N_AUG, N_ACTIONS)
        r_idx = np.arange(S * G)
        prob = softmax(flat[r_idx, aug.ravel()]).reshape(S, G, N_ACTIONS)
        a = (rng.random((S, G)) > prob[..., A_COMPUTE]).astype(np.int64)
        comp = (a == A_COMPUTE) & ~done
        q_eff = np.where(hinted & prev_err, q + lam * (1 - q), q)
        ok = rng.random((S, G)) < q_eff
        role = np.where(comp & ~ok, 2, np.where(comp & ok & prev_err, 1, 0))
        states.append(aug.copy()); actions.append(a); roles.append(role)
        ans = (a == A_ANSWER) & ~done
        p_ok_eff = np.where(hinted, np.minimum(0.98, p_ok + lam_ok * (1 - p_ok)), p_ok)
        p_correct = np.where((state % 2) == S_OK, p_ok_eff, p_err)
        hit = rng.random((S, G)) < p_correct
        reward = np.where(ans, hit.astype(np.float64), reward)
        done = done | ans
        nxt = np.minimum(t + 1, TURNS - 1) * 2 + np.where(ok, S_OK, S_ERR)
        state = np.where(comp, nxt, state)
    return reward, hinted, np.stack(states), np.stack(actions), np.stack(roles)


def group_adv(reward):
    mu = reward.mean(axis=1, keepdims=True)
    sd = reward.std(axis=1, keepdims=True)
    return np.where(sd > 0, (reward - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def stratified_adv(reward, hinted, eta=2.0, weight=None):
    adv = group_adv(reward)
    mu_g = reward.mean(axis=1, keepdims=True)
    out = np.zeros_like(adv)      # empty_like + '+=' accumulates into garbage
    for key in (True, False):
        m = hinted == key
        cnt = m.sum(axis=1, keepdims=True).clip(min=1)
        mu_s = (reward * m).sum(axis=1, keepdims=True) / cnt
        if weight is None:
            w = cnt / (cnt + eta)
        else:
            w = weight
        shift = w * (mu_s - mu_g) / np.where(adv.std(axis=1, keepdims=True) > 0,
                                             reward.std(axis=1, keepdims=True), 1.0)
        out += np.where(m, -shift, 0.0)
    return adv + out


def eb_weight_from_window(window):
    if not window:
        return 0.0, 0.0
    d = np.array([w[0] for w in window]); v = np.array([w[1] for w in window])
    tau2 = max(0.0, float((d ** 2).mean() - v.mean()))
    return tau2, (tau2 / (tau2 + v.mean()) if tau2 > 0 else 0.0)


HIDE_HINT = False


def train(method, lam, seeds, steps, G, lr, rng, window_batches=5, force_weight=None,
          ref_gnorm=None):
    theta = np.zeros((seeds, N_AUG, N_ACTIONS))
    window = []
    acc_hist, grad_norms = [], []
    for it in range(steps):
        reward, hinted, states, actions, roles = rollout(theta, G, seeds, lam, rng,
                                                         hide_hint=HIDE_HINT)
        adv = group_adv(reward)
        if method == "scaleMatched":
            # Same intervention magnitude as the stratified arm, spent uniformly:
            # the control for "stratification is just a smaller step size".
            ref = stratified_adv(reward, hinted, eta=2.0)
            gamma = float(np.abs(ref).mean() / max(np.abs(adv).mean(), 1e-9))
            adv = adv * gamma
        if method in ("biStrat", "biStratEB"):
            if method == "biStrat":
                adv = stratified_adv(reward, hinted, eta=2.0)
            else:
                # Unbiased Var(mean) per stratum: m(1-m)/(n-1).  Using the
                # masked array's var() mixes the zeroed entries in and divides by
                # n, which understates v by ~2-4x and inflates tau2 -- that is what
                # made EB behave like fixed eta at lambda = 0.
                nh = np.maximum(hinted.sum(1), 1.0)
                nc = np.maximum((~hinted).sum(1), 1.0)
                mh = (reward * hinted).sum(1) / nh
                mc = (reward * ~hinted).sum(1) / nc
                d = mh - mc
                v = mh * (1 - mh) / np.maximum(nh - 1, 1) + mc * (1 - mc) / np.maximum(nc - 1, 1)
                window.extend(zip(d.tolist(), v.tolist()))
                window = window[-window_batches * 16:]
                _, w = eb_weight_from_window(window)
                if force_weight is not None:      # audit: EB with module 1 switched off
                    w = force_weight
                adv = stratified_adv(reward, hinted, weight=w)
        # policy gradient on the sampled (state, action) pairs
        grad = np.zeros_like(theta)
        theta_b = np.broadcast_to(theta[:, None, :, :],
                                  (seeds, G, N_AUG, N_ACTIONS))
        flat_theta = theta_b.reshape(seeds * G, N_AUG, N_ACTIONS)
        r_idx = np.arange(seeds * G)
        rows = np.arange(seeds)[:, None] * N_AUG
        for t in range(TURNS):
            idx = states[t] + rows
            prob = softmax(flat_theta[r_idx, states[t].ravel()]
                           ).reshape(seeds, G, N_ACTIONS)
            a_t = adv
            if method == "biTraj":                    # err := min(A,0), rec := max(A,0)
                a_t = np.where(roles[t] == 2, np.minimum(adv, 0.0), adv)
                a_t = np.where(roles[t] == 1, np.maximum(adv, 0.0), a_t)
            onehot = np.eye(N_ACTIONS)[actions[t]]
            g = (onehot - prob) * a_t[:, :, None]
            np.add.at(grad.reshape(-1, N_ACTIONS), idx.reshape(-1), g.reshape(-1, N_ACTIONS))
        gn = float(np.sqrt((grad ** 2).sum(axis=(1, 2)).mean()))
        grad_norms.append(gn)
        step_lr = lr
        if ref_gnorm is not None and it < len(ref_gnorm) and gn > 0:
            step_lr = lr * ref_gnorm[it] / gn          # matched update magnitude
        theta += step_lr * grad / (G * seeds)
        if it % 50 == 0:
            acc_hist.append(greedy_acc(theta, lam, rng)[0])
    acc, comp = greedy_acc(theta, lam, rng)
    return theta, (acc, comp, float(np.mean(grad_norms))), grad_norms


def greedy_acc(theta, lam, rng, q=0.35, n=2000):
    """Greedy-policy accuracy and mean number of computations per episode."""
    r, _, _, actions, _ = rollout(theta, n, theta.shape[0], lam, rng, q=q)
    computes = (actions == A_COMPUTE).sum(axis=0).mean(axis=1)
    return r.mean(axis=1), computes


def reference_policy():
    """Compute on every turn but the last, then answer -- the yardstick for dR.

    dR is an *environment* property, so it is measured under a fixed reference
    behaviour rather than under whatever policy training happens to produce.
    """
    th = np.zeros((1, N_AUG, N_ACTIONS))
    for h in (0, N_STATES):
        for t in range(TURNS):
            for c in (S_OK, S_ERR):
                th[0, h + t * 2 + c] = ([+10.0, -10.0] if t < TURNS - 1 else [-10.0, +10.0])
    return th


def measure_dR(lam, rng, q=0.35, n=20000, lam_ok=None):
    """Emergent success gap under the reference policy: measured, never set."""
    r, hinted, _, _, _ = rollout(reference_policy(), n, 1, lam, rng, q=q, lam_ok=lam_ok,
                                 hide_hint=HIDE_HINT)
    return float(r[hinted].mean() - r[~hinted].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.25)
    ap.add_argument("--lams", default="0,0.2,0.4,0.6,0.8")
    ap.add_argument("--hide-hint", action="store_true",
                    help="keep the hint out of the observation (module 1's actual regime)")
    ap.add_argument("--match-lr", action="store_true",
                    help="rescale each arm's update to vanilla's per-step gradient norm")
    ap.add_argument("--dr-theory", action="store_true",
                    help="print the derived balance threshold |dR|* = 2 sigma sqrt(1/|S|-1/G)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    global HIDE_HINT
    HIDE_HINT = args.hide_hint
    if args.dr_theory:
        p = 0.35; sigma = (p * (1 - p)) ** 0.5
        thr = 2 * sigma * (1 / 4 - 1 / 8) ** 0.5
        print(f"theory: sigma={sigma:.3f} -> |dR|* = 2*sigma*sqrt(1/|S|-1/G) = {thr*100:.1f}pp")
    lams = [float(x) for x in args.lams.split(",")]
    ref_gn = {}
    print(f"seeds={args.seeds} steps={args.steps} G={args.g} lr={args.lr}")
    arms = ("vanilla", "biTraj", "biStrat", "biStratEB", "scaleMatched")
    print(f"{'lambda':>7} {'dR':>8} " + " ".join(f"{m:>10}" for m in arms)
          + "   computes|gradnorm " + " ".join(f"{m[:6]:>13}" for m in arms))
    t0 = time.time()
    for lam in lams:
        dR = measure_dR(lam, rng)
        row, comps = [], []
        for m in arms:
            theta_m, (acc, computes, gn), _gns = train(
                m, lam, args.seeds, args.steps, args.g, args.lr, rng,
                ref_gnorm=(ref_gn[lam] if args.match_lr and m != "vanilla" else None))
            if m == "vanilla":
                ref_gn[lam] = _gns
            if m == "vanilla":                 # dR measured under the *learned* policy
                rr, hh, _, _, _ = rollout(theta_m, 4000, args.seeds, lam, rng)
                post_dR = float((rr * hh).sum() / hh.sum()
                                - (rr * ~hh).sum() / (~hh).sum())
            row.append((float(np.mean(acc)), float(np.std(acc, ddof=1))))
            comps.append((float(np.mean(computes)), gn))
        print(f"{lam:7.2f} {dR:8.4f} (post {post_dR:+.4f}) " + " ".join(f"{m:6.3f}±{sd:4.3f}" for m, sd in row)
              + "   " + " ".join(f"{c:5.2f}/{g:5.3f}" for c, g in comps))
    print(f"\nwall clock: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
