"""E7/E8: the (ell, L) phase diagram and the shortest emittable repair (0 GPU).

E7: every clean level with (ell, L, Q_hat), plus the per-token NLL needed for a
whole-action emission probability of 0.2 at that length.

E8: for each state, the shortest level that still repairs the task
(Q_hat >= beta) and is emittable at whole-action probability tau.  tau is swept
because 0.2 is the plan's strong bar and 1e-3 a permissive one.

Usage::

    python -m scripts.e7_e8_phase \
        --levels runs/b2/s3/per_level_ell_table.json \
        --out runs/b2/s3/e7_e8_phase.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TAUS = (0.5, 0.2, 0.05, 0.01, 1e-3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", required=True)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = json.load(open(a.levels))
    for r in rows:
        r["nll_per_token"] = r["ell"] / r["tokens"]
        # per-token NLL that a whole-action P=0.2 would require at this length
        r["need_nll_per_token_p02"] = -math.log(0.2) / r["tokens"]
        r["pass_repair"] = (r.get("q_mean") or 0.0) >= a.beta
        for tau in TAUS:
            r[f"emit_p{tau}"] = r["ell"] <= -math.log(tau)
    states = sorted({r["task_id"] for r in rows})
    e8 = {}
    for tau in TAUS:
        need = -math.log(tau)
        per = {}
        for r in rows:
            if not r["pass_repair"] or r["ell"] > need:
                continue
            t = r["task_id"]
            if t not in per or r["tokens"] < per[t]["tokens"]:
                per[t] = {"level": r["level"], "tokens": r["tokens"],
                          "ell": r["ell"], "q_mean": r.get("q_mean")}
        e8[f"tau={tau}"] = {"need_ell": need, "states": per,
                            "n_states": len(per)}
    # per state: min ell among repairing levels (the best any externalizer can offer)
    best = {}
    for t in states:
        cand = [r for r in rows if r["task_id"] == t and r["pass_repair"]]
        best[t] = min(({"level": r["level"], "tokens": r["tokens"], "ell": r["ell"],
                        "q_mean": r.get("q_mean")} for r in cand),
                      key=lambda x: x["ell"], default=None)
    out = {"n_levels": len(rows), "n_states": len(states),
           "taus": list(TAUS), "e8_shortest": e8,
           "best_repair_per_state": best,
           "phase": [{k: r.get(k) for k in
                      ("task_id", "level", "tokens", "ell", "nll_per_token",
                       "need_nll_per_token_p02", "q_mean", "pass_repair")}
                     for r in rows]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"n_levels": len(rows), "n_states": len(states),
                      "e8_counts": {t: v["n_states"] for t, v in e8.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
