"""Track A: decompose P(success) into reach x emit x complete (0 GPU).

For each of the 17 repaired states we ask where the feedback signal is lost:

1. **reach** -- of the k=8 deployment rollouts, how many arrive at the same
   decision state?  The state is identified by the observation immediately
   before step ``k*`` in the repaired trajectory (normalised to 160 chars) and
   the rollout must have at least ``k* + 1`` steps.  This is the plan's
   "step count + observation signature" proxy; it cannot distinguish two
   different histories that happen to show the same observation.
2. **emit** -- does the model put mass on the corrected action at that prefix?
   Two numbers from ``probe_repair_nll --greedy-match`` on the ``@star`` record:
   the token-level argmax match rate, and exact greedy reproduction
   (``first_mismatch is None``).
3. **complete** -- Q_hat of the corrected action from the repair record
   (success rate of n unaided continuations under H0).

The product is compared with the observed per-task success of the same alias on
the 32-state panel.  A large gap says the loss is in generalisation/execution,
not in any of the three measured factors.

Usage::

    python -m scripts.track_a_decompose \
        --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
        --answers runs/b2/s3/p0_answers.json \
        --probe runs/b2/s3/p0fix_theta0.json \
        --matrix runs/b2/s3/feedback_panel32/matrix.json \
        --rollout-root runs/b2/s3/feedback_panel32/rollouts \
        --out runs/b2/s3/track_a.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path


def norm(s: str, n: int = 160) -> str:
    return re.sub(r"\s+", " ", s or "").strip()[:n]


def norm_code(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def reach_strict(tid: str, k: int, ref_steps: list[dict], roll_dir: str) -> tuple[float | None, int]:
    """Stricter reach: the first k* actions must be identical to the repaired trace."""
    fs = glob.glob(f"{roll_dir}/*/{tid}.json")
    if not fs:
        return None, 0
    ref = [norm_code(s.get("code", "")) for s in ref_steps[:k]]
    hit = 0
    for f in fs:
        try:
            j = json.load(open(f))
        except Exception:
            continue
        steps = j.get("steps", [])
        if len(steps) < k:
            continue
        if [norm_code(s.get("code", "")) for s in steps[:k]] == ref:
            hit += 1
    return hit / len(fs), len(fs)


def reach(tid: str, k: int, sig: str, roll_dir: str) -> tuple[float | None, int]:
    fs = glob.glob(f"{roll_dir}/*/{tid}.json")
    if not fs:
        return None, 0
    hit = 0
    for f in fs:
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if len(j.get("steps", [])) < k + 1:
            continue
        if any(sig and sig in norm(s.get("output", "")) for s in j["steps"][: k + 1]):
            hit += 1
    return hit / len(fs), len(fs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--rollout-root", required=True)
    ap.add_argument("--aliases", default="theta0,feedback_s100")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    reps = {r["task_id"]: r for r in json.load(open(a.repairs))
            if r.get("status") == "repaired"}
    ans = {r["task_id"]: r for r in json.load(open(a.answers))}
    probe = json.load(open(a.probe))
    probe = probe.get("theta0", probe)
    matrix = json.load(open(a.matrix))
    aliases = [x for x in a.aliases.split(",") if x]

    rows = []
    for tid, r in sorted(reps.items()):
        k = int(r["k_star"])
        steps = r["spliced"]["steps"]
        sig = norm(steps[k - 1]["output"])
        p = probe.get(tid + "@star", {})
        emit_tokens = 1.0 if p.get("first_mismatch") is None else float(p.get("argmax_match_rate", 0.0))
        emit_exact = 1.0 if p.get("first_mismatch") is None else 0.0
        q = ans.get(tid, {}).get("q_mean")
        row = {"task_id": tid, "k_star": k, "emit_tokens": emit_tokens,
               "emit_exact": emit_exact, "q_mean": q,
               "signature": sig[:80]}
        for alias in aliases:
            rd = Path(a.rollout_root) / f"{alias}__H0"
            R, n = reach(tid, k, sig, str(rd))
            RS, _ = reach_strict(tid, k, steps, str(rd))
            cell = matrix.get("cells", {}).get(f"{alias}|H0", {})
            obs = cell.get("per_task_success", {}).get(tid)
            row[f"reach_{alias}"] = R
            row[f"reach_strict_{alias}"] = RS
            row[f"n_{alias}"] = n
            row[f"observed_{alias}"] = obs
        rows.append(row)

    summary = {"n_states": len(rows)}
    for alias in aliases:
        vals = [x[f"reach_{alias}"] for x in rows if x[f"reach_{alias}"] is not None]
        strict = [x[f"reach_strict_{alias}"] for x in rows
                  if x[f"reach_strict_{alias}"] is not None]
        obs = [x[f"observed_{alias}"] for x in rows if x[f"observed_{alias}"] is not None]
        summary[alias] = {
            "reach_mean": st.mean(vals) if vals else None,
            "reach_strict_mean": st.mean(strict) if strict else None,
            "observed_success_mean": st.mean(obs) if obs else None,
            "product_reach_x_emit_tokens_x_q": st.mean(
                [x[f"reach_{alias}"] * x["emit_tokens"] * x["q_mean"]
                 for x in rows if x[f"reach_{alias}"] is not None and x["q_mean"] is not None]),
            "product_reach_x_emit_exact_x_q": st.mean(
                [x[f"reach_{alias}"] * x["emit_exact"] * x["q_mean"]
                 for x in rows if x[f"reach_{alias}"] is not None and x["q_mean"] is not None]),
        }
    summary["emit_tokens_mean"] = st.mean([x["emit_tokens"] for x in rows])
    summary["emit_exact_rate"] = st.mean([x["emit_exact"] for x in rows])
    summary["q_mean"] = st.mean([x["q_mean"] for x in rows if x["q_mean"] is not None])

    payload = {"summary": summary, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))
    print(f"{'task':12s} k   R0   R1 emTok emEx    Q  obs0 obs1")
    for x in rows:
        print(f"{x['task_id']:12s} {x['k_star']:2d} "
              f"{x.get('reach_theta0', float('nan')) or 0:.2f} "
              f"{x.get('reach_feedback_s100', float('nan')) or 0:.2f} "
              f"{x['emit_tokens']:.2f} {x['emit_exact']:.0f} {x['q_mean']:.2f} "
              f"{x.get('observed_theta0') or 0:.2f} {x.get('observed_feedback_s100') or 0:.2f}")


if __name__ == "__main__":
    main()
