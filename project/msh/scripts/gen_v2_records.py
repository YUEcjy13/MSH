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
    ap.add_argument("--limit", type=int, default=0)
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
                      "q_error": 0}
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
            est = estimate_q(traj, k, act, n=1, max_steps=a.max_steps,
                             workers=1, model_name=a.alias, harness_suffix="",
                             hook_spec=[])
        except Exception as e:
            stats["q_error"] += 1
            print(json.dumps({"task": tid, "q_error": repr(e)[:120]}), flush=True)
            continue
        if est.q < 1.0:
            continue
        stats["verified"] += 1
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
    print(json.dumps({"n_records": len(out), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
