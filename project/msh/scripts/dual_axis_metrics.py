"""Dual-axis intervention metrics (work order 2027-01-11, Step 1).

Reads a diagnostic JSON produced by ``math_probe --mode diag`` and computes, for
the biFull arm (module 1 + module 2):

  vanilla_adv          A_van = (R - mu_G) / sd_G, the shared-baseline reference
  final_adv            module 1 (stratified baseline, eta=2) then module 2
                       (err := min(A,0), rec := max(A,0))
  MGM_sign             (sum|A_van| - sum|A_final|) / sum|A_van|   [historical]
  MGM_mag              mean |A_final - A_van| over tokens
  TIM                  sum|A_final - A_van| n_tok / sum|A_van| n_tok
  delta_A_clean_assist mean advantage of *clean* successful trajectories under
                       the stratified baseline minus the same under vanilla

The hint flag is reconstructed from the injection rule: inside every group of G,
even indices were injected (unconditional parity), so no extra field is needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def strata(g):
    R = [e["reward"] for e in g]
    mu = sum(R) / len(R)
    return mu


def compute(episodes, G, eta=2.0):
    groups = [episodes[i:i + G] for i in range(0, len(episodes), G)]
    per = []
    for g in groups:
        R = [e["reward"] for e in g]
        mu = sum(R) / len(R)
        sd = (sum((x - mu) ** 2 for x in R) / len(R)) ** 0.5
        mus = {}
        for key in (True, False):
            S = [e["reward"] for e in g if e["_hint"] == key]
            mus[key] = ((len(S) * (sum(S) / len(S)) + eta * mu) / (len(S) + eta)) if S else mu
        for e in g:
            a_van = (e["reward"] - mu) / sd if sd > 0 else 0.0
            a_strat = (e["reward"] - mus[e["_hint"]]) / sd if sd > 0 else 0.0
            turns = e.get("turns_detail") or []
            if not turns:                       # older files
                turns = [{"role": r, "ntok": 1} for r in e.get("roles", [])]
            fin = []
            for t in turns:
                a = a_strat
                if t["role"] == "err":
                    a = min(a, 0.0)
                elif t["role"] == "rec":
                    a = max(a, 0.0)
                fin.append((a, t["ntok"]))
            per.append({"hint": e["_hint"], "reward": e["reward"], "a_van": a_van,
                        "a_strat": a_strat, "final": fin})
    tot_van = tot_flip = tot_abs_delta = 0.0
    ntok = 0
    clean_assist, clean_van = [], []
    for p in per:
        for a, w in p["final"]:
            tot_van += abs(p["a_van"]) * w
            tot_flip += abs(a) * w
            tot_abs_delta += abs(a - p["a_van"]) * w
            ntok += w
        if (not p["hint"]) and p["reward"] > 0:
            clean_assist.append(p["a_strat"])
            clean_van.append(p["a_van"])
    return {
        "n_episodes": len(per), "n_tokens": ntok,
        "MGM_sign": (tot_van - tot_flip) / tot_van if tot_van else None,
        "MGM_mag": tot_abs_delta / ntok if ntok else None,
        "TIM": tot_abs_delta / tot_van if tot_van else None,
        "delta_A_clean_assist": ((sum(clean_assist) / len(clean_assist))
                                 - (sum(clean_van) / len(clean_van))) if clean_assist else None,
        "n_clean_success": len(clean_assist),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = json.loads(Path(args.episodes).read_text())
    eps = d["episodes"]
    for i, e in enumerate(eps):
        e["_hint"] = ((i % args.g) % 2 == 0)
    res = compute(eps, args.g)
    res["source"] = args.episodes
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
