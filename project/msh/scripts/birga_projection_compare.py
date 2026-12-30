"""Compare group-level vs trajectory-level Bi-RGA projection on stored rollouts.

Work order 2026-12-31c step 1 (0 GPU).  Input is the ``episodes`` field written by
``bfcl_probe.py``, which already carries, per trajectory: reward, the role of each
turn (err / rec / norm), and the group-normalised advantage adv.

Two readings of step 2:

  Group   -- per group, the mean advantage over that group's err turns.  If it is
             positive the whole err block is shifted down so the mean is 0
             (likewise rec, shifted up if negative).  This is the "uniform
             translation" version we have been quoting.
  Traj    -- within a trajectory every token shares adv_i, so the group-free
             reading is simply err := min(adv_i, 0), rec := max(adv_i, 0).

The point of the comparison is the blind spot: one success in a group of eight can
leave the group's err mean negative while that success's err turns still carry
+1.5.  Reported quantities are exactly the five the work order lists.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path):
    d = json.loads(Path(path).read_text())
    eps = d["episodes"]
    g = 8
    groups = [eps[i:i + g] for i in range(0, len(eps), g)]
    return d, groups


def role_advs(traj, role):
    """Advantage repeated once per turn of that role (turn-weighted, tokens unknown)."""
    return [traj["adv"]] * sum(1 for r in traj["roles"] if r == role)


def summarise(groups):
    out = defaultdict(float)
    n_err_traj = n_rec_traj = 0
    err_won = rec_lost = 0
    for g in groups:
        for t in g:
            has_err = any(r == "err" for r in t["roles"])
            has_rec = any(r == "rec" for r in t["roles"])
            n_err_traj += has_err
            n_rec_traj += has_rec
            if has_err and t["reward"] > 0:
                err_won += 1
            if has_rec and t["reward"] == 0:
                rec_lost += 1
        # group-level means
        errs = [a for t in g for a in role_advs(t, "err")]
        recs = [a for t in g for a in role_advs(t, "rec")]
        out["n_err_turns"] += len(errs)
        out["n_rec_turns"] += len(recs)
        out["group_err_mean_pos"] += int(bool(errs) and sum(errs) / len(errs) > 0)
        out["group_rec_mean_neg"] += int(bool(recs) and sum(recs) / len(recs) < 0)
    out["n_groups"] = len(groups)
    out["n_err_traj"] = n_err_traj
    out["n_rec_traj"] = n_rec_traj
    out["n_err_traj_won"] = err_won      # successful trajectories carrying an err turn
    out["n_rec_traj_lost"] = rec_lost    # failed trajectories carrying a rec turn
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", default="runs/hijack_rl/birga_projection_compare.json")
    args = ap.parse_args()

    d, groups = load(args.episodes)
    s = summarise(groups)

    # ---- per-approach effects ---------------------------------------------
    def apply(scheme):
        """Return (A_err|R=1, A_rec|R=0, removed_mass, total_mass, traj_triggers)."""
        err_won, rec_lost = [], []
        removed = 0.0
        total = 0.0
        trig_err = trig_rec = 0
        err_groups = rec_groups = 0
        for g in groups:
            errs = [a for t in g for a in role_advs(t, "err")]
            recs = [a for t in g for a in role_advs(t, "rec")]
            m_err = (sum(errs) / len(errs)) if errs else None
            m_rec = (sum(recs) / len(recs)) if recs else None
            g_err = g_rec = False
            for t in g:
                a = t["adv"]
                for role in t["roles"]:
                    total += abs(a)
                if scheme == "traj":
                    if any(r == "err" for r in t["roles"]) and a > 0:
                        trig_err += 1; g_err = True
                    if any(r == "rec" for r in t["roles"]) and a < 0:
                        trig_rec += 1; g_rec = True
                    for role in t["roles"]:
                        if role == "err" and a > 0:
                            removed += a                      # +A -> 0
                        if role == "rec" and a < 0:
                            removed += -a                     # -|A| -> 0
                        if role == "err" and t["reward"] > 0:
                            err_won.append(min(a, 0.0))
                        if role == "rec" and t["reward"] == 0:
                            rec_lost.append(max(a, 0.0))
                else:
                    if m_err is not None and m_err > 0 and any(r == "err" for r in t["roles"]):
                        trig_err += 1
                    if m_rec is not None and m_rec < 0 and any(r == "rec" for r in t["roles"]):
                        trig_rec += 1
                    for role in t["roles"]:
                        if role == "err":
                            adj = a - (m_err if m_err and m_err > 0 else 0.0)
                            removed += max(0.0, a) - max(0.0, adj) if a > 0 else 0.0
                            if t["reward"] > 0:
                                err_won.append(adj)
                        elif role == "rec":
                            adj = a - (m_rec if m_rec and m_rec < 0 else 0.0)
                            removed += abs(min(0.0, a)) - abs(min(0.0, adj))
                            if t["reward"] == 0:
                                rec_lost.append(adj)
            if g_err and scheme == "traj":
                err_groups += 1
            if g_rec and scheme == "traj":
                rec_groups += 1
        mean = lambda v: (sum(v) / len(v)) if v else None
        return {"A_err_won": mean(err_won), "A_rec_lost": mean(rec_lost),
                "removed_mass": removed, "total_mass": total,
                "removed_share": removed / total if total else None,
                "traj_err_hits": trig_err, "traj_rec_hits": trig_rec,
                "err_groups": err_groups, "rec_groups": rec_groups,
                "n_err_won_turns": len(err_won), "n_rec_lost_turns": len(rec_lost)}

    base = {"A_err_won": None, "A_rec_lost": None,
            "removed_mass": 0.0, "total_mass": 0.0, "removed_share": 0.0,
            "traj_err_hits": 0, "traj_rec_hits": 0, "err_groups": 0, "rec_groups": 0,
            "n_err_won_turns": 0, "n_rec_lost_turns": 0}
    # before any projection
    for g in groups:
        for t in g:
            for a, role in [(t["adv"], r) for r in t["roles"]]:
                base["total_mass"] += abs(a)
                if role == "err" and t["reward"] > 0:
                    base["n_err_won_turns"] += 1
                if role == "rec" and t["reward"] == 0:
                    base["n_rec_lost_turns"] += 1
    # before-means on won/lost subsets
    pre_err = [t["adv"] for g in groups for t in g
               for r in t["roles"] if r == "err" and t["reward"] > 0]
    pre_rec = [t["adv"] for g in groups for t in g
               for r in t["roles"] if r == "rec" and t["reward"] == 0]
    base["A_err_won"] = sum(pre_err) / len(pre_err) if pre_err else None
    base["A_rec_lost"] = sum(pre_rec) / len(pre_rec) if pre_rec else None

    grp = apply("group")
    trj = apply("traj")

    # ---- pathology prevalence (work order §2.4) ---------------------------
    prev = 0
    for g in groups:
        hot = False
        for t in g:
            if any(r == "err" for r in t["roles"]) and t["adv"] > 0:
                hot = True
            if any(r == "rec" for r in t["roles"]) and t["adv"] < 0:
                hot = True
        prev += hot

    res = {
        "source": args.episodes,
        "n_groups": s["n_groups"],
        "n_err_traj": s["n_err_traj"], "n_rec_traj": s["n_rec_traj"],
        "n_err_traj_won": s["n_err_traj_won"], "n_rec_traj_lost": s["n_rec_traj_lost"],
        "n_err_turns": s["n_err_turns"], "n_rec_turns": s["n_rec_turns"],
        "group_err_mean_pos_groups": s["group_err_mean_pos"] / s["n_groups"],
        "group_rec_mean_neg_groups": s["group_rec_mean_neg"] / s["n_groups"],
        # trajectories that fire, and groups that contain at least one of them
        "traj_err_trigger_trajectories": trj["traj_err_hits"],
        "traj_rec_trigger_trajectories": trj["traj_rec_hits"],
        "traj_err_trigger_groups": trj["err_groups"] / s["n_groups"],
        "traj_rec_trigger_groups": trj["rec_groups"] / s["n_groups"],
        "pathology_prevalence": prev / s["n_groups"],
        "before": base, "group": grp, "traj": trj,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
