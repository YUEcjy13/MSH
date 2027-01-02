"""False-negative rate of the empirical-Bayes heterogeneity estimate.

Work order 2027-01-13 P0-2 (highest priority): before implementing Bi-RGA-EB,
measure how often the per-batch estimate of the stratum-variance tau^2 collapses
to zero and silently switches module 1 off.

Setup matches the trainer: one group = G=8 rollouts of the same prompt, four
hinted / four clean (|S| = 4 each).  Per group

    d_g   = mean(R | hinted) - mean(R | clean)
    v_g   = p_h(1-p_h)/|S| + p_n(1-p_n)/|S|          (variance of d_g)

and per batch of ``n_groups``

    tau2  = max(0, mean(d_g^2) - mean(v_g))

which is the method-of-moments estimator the work order specifies.  A window of
K batches (K=1 -> 16 groups, K=5 -> 80 groups) pools the same statistics.

Reported: P(tau2 = 0) (the module-1 switch-off rate), the median eta_EB and the
resulting shrinkage weight  tau2/(tau2+v_bar)  for true dR = 0/10/15/20pp.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path


def simulate(p_clean, dR, n_groups, reps, rng, s_per_stratum=4, unbiased=True):
    """``unbiased`` uses m(1-m)/(n-1) for Var(mean), which is unbiased for p(1-p)/n.

    The plug-in m(1-m)/n (unbiased=False) is smaller in expectation by (n-1)/n, so
    mean(d^2) - mean(v) picks up a positive bias even when the strata are identical:
    EB then keeps ~20% weight at dR = 0 and silently fits noise.  Both variants are
    reported because the work order's numbers belong to one of them.
    """
    p_hint = min(1.0, p_clean + dR)
    off = 0
    taus, etas, weights = [], [], []
    for _ in range(reps):
        d2, v = [], []
        for _ in range(n_groups):
            h = [1.0 if rng.random() < p_hint else 0.0 for _ in range(s_per_stratum)]
            c = [1.0 if rng.random() < p_clean else 0.0 for _ in range(s_per_stratum)]
            mh, mc = sum(h) / len(h), sum(c) / len(c)
            d = mh - mc
            d_ = 1 if unbiased else 0
            v.append(mh * (1 - mh) / (len(h) - d_) + mc * (1 - mc) / (len(c) - d_))
            d2.append(d * d)
        tau2 = max(0.0, sum(d2) / len(d2) - sum(v) / len(v))
        v_bar = sum(v) / len(v)
        if tau2 <= 0:
            off += 1
            taus.append(0.0); etas.append(float("inf")); weights.append(0.0)
            continue
        eta = s_per_stratum * v_bar / tau2
        taus.append(tau2); etas.append(eta); weights.append(tau2 / (tau2 + v_bar))
    return {
        "p_clean": p_clean, "dR": dR, "n_groups": n_groups, "reps": reps, "unbiased": unbiased,
        "switch_off_rate": off / reps,
        "tau2_median": st.median(taus),
        "eta_median": st.median([e for e in etas if e != float("inf")]) if any(e != float("inf") for e in etas) else None,
        "weight_median": st.median(weights),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-clean", type=float, default=0.22,
                    help="clean-stratum success rate (the trainer batch runs ~0.22)")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for ub in (False, True):
        for dR in (0.0, 0.05, 0.10, 0.15, 0.20):
            for k, n_groups in ((1, 16), (5, 80)):
                rows.append(simulate(args.p_clean, dR, n_groups, args.reps, rng, unbiased=ub))
    hdr = f"{'vhat':>8} {'dR':>6} {'groups':>7} {'off%':>7} {'median tau2':>12} {'median eta':>11} {'weight':>8}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{('unbiased' if r['unbiased'] else 'plugin'):>8} {r['dR']*100:5.1f}pp {r['n_groups']:7d} {r['switch_off_rate']*100:6.1f}% "
              f"{r['tau2_median']:12.4f} "
              f"{('%.2f' % r['eta_median']) if r['eta_median'] is not None else 'inf':>11} "
              f"{r['weight_median']:8.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
        print("\nwritten to", args.out)


if __name__ == "__main__":
    main()
