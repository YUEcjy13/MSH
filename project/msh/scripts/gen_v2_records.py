"""V2 records: generate the action *with* feedback, verify it, then distil it.

The current feedback-KL objective only transfers "don't do X" (E21: the loss
falls but the decision token never moves).  V2 instead asks the model, in the
feedback context, what to do; keeps the generated action only if one unaided
continuation after splicing it completes the task; and trains CE on
``prefix -> action`` *without* feedback.

Requires a running vLLM student (the deployment alias) and AppWorld.

Usage::

    python -m scripts.gen_v2_records \
        --records runs/b2/s3/feedback_kl_sweep_records.jsonl \
        --rollouts runs/b2/warmstart_rollout_s100 \
        --out runs/b2/s3/v2_records.jsonl \
        --alias theta0 --workers 4 --max-steps 40
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from msh.agent import extract_code
from msh.trace import Step, Trajectory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alias", default="theta0")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--n", type=int, default=3,
                    help="continuations per generated action.  n=1 with q>=1 rejects "
                         "~36%% of correct actions because Q_hat is ~64%%")
    ap.add_argument("--q-min", type=float, default=0.5,
                    help="accept when q >= this; 0.5 matches the ladder's beta")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--debug-out", default="",
                    help="JSONL of every generated action and its verification Q, "
                         "so a 0/N verification rate can be diagnosed (bad actions vs "
                         "a broken verifier)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from msh.counterfactual import estimate_q
    from msh.students import student

    rows = [json.loads(line) for line in open(a.records) if line.strip()]
    if a.limit:
        rows = rows[: a.limit]

    def traj_for(tid: str) -> Trajectory | None:
        fs = glob.glob(f"{a.rollouts}/**/{tid}.json", recursive=True)
        return Trajectory.load(fs[0]) if fs else None

    pol, _ = student(model_name=a.alias, seed=20261222)
    out, stats = [], {"generated": 0, "no_code": 0, "verified": 0, "no_traj": 0,
                      "q_error": 0, "action_errors_immediately": 0,
                      "runs_but_task_fails": 0}
    dbg = open(a.debug_out, "w") if a.debug_out else None
    for i, r in enumerate(rows, 1):
        tid = r["task_id"]
        k = int((r.get("meta") or {}).get("k_star", -1))
        traj = traj_for(tid)
        if traj is None or k < 0:
            stats["no_traj"] += 1
            continue
        msgs = [dict(m) for m in r["prefix"]] + [
            {"role": "user", "content": r["feedback"]}]
        po = pol(msgs)
        code, assistant = extract_code(po.content or "")
        if not code:
            stats["no_code"] += 1
            continue
        stats["generated"] += 1
        if a.dry_run:
            continue
        act = Step(index=k, assistant=assistant, code=code, output="", source="student")
        try:
            est = estimate_q(traj, k, act, n=a.n, max_steps=a.max_steps,
                             workers=min(a.n, 4), model_name=a.alias,
                             harness_suffix="", hook_spec=[])
        except Exception as e:
            stats["q_error"] += 1
            print(json.dumps({"task": tid, "q_error": repr(e)[:120]}), flush=True)
            continue
        outcome = "verified"
        if est.q < a.q_min:
            # Distinguish "the action itself errors" (grounding) from "the action
            # runs but the task still fails" (continuation noise), per the
            # protocol's four-way classification.
            act_err = any(
                len(c.steps) > k and any(m in (c.steps[k].output or "")
                                         for m in ("Execution failed", "Traceback", "Exception"))
                for c in est.continuations)
            outcome = "action_errors_immediately" if act_err else "runs_but_task_fails"
        stats[outcome] += 1
        if dbg is not None:
            dbg.write(json.dumps({"task_id": tid, "k_star": k, "q": est.q,
                                  "n": est.n, "outcome": outcome, "code": code,
                                  "assistant": assistant[:2000]},
                                 ensure_ascii=False) + "\n")
            dbg.flush()
        if outcome != "verified":
            continue
        out.append({"task_id": tid, "prefix": r["prefix"], "target": assistant,
                    "feedback": r["feedback"],
                    "meta": {"k_star": k, "source": "v2_verified",
                             "generated_with_feedback": True}})
        if i % 10 == 0:
            print(json.dumps({"i": i, "stats": stats}, ensure_ascii=False), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if dbg is not None:
        dbg.close()
    print(json.dumps({"n_records": len(out), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
