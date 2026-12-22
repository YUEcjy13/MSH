"""Sanity check for the V2 verifier: a known repaired action must give Q=1.

If a verified-in-the-ladder action also fails here, the continuation harness is
broken and a 0/N V2 verification rate says nothing about action quality.

Usage (inside a job with vLLM running)::

    python -m scripts.q_sanity --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
        --rollouts runs/b2/warmstart_rollout_s100 --task-id 22cc237_3 --alias theta0
"""

from __future__ import annotations

import argparse
import glob
import json

from msh.counterfactual import estimate_q
from msh.trace import Step, Trajectory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--alias", default="theta0")
    ap.add_argument("--max-steps", type=int, default=40)
    a = ap.parse_args()

    rep = {r["task_id"]: r for r in json.load(open(a.repairs))}[a.task_id]
    k = int(rep["k_star"])
    fixed = rep["spliced"]["steps"][k]
    act = Step(index=k, assistant=fixed["assistant"], code=fixed["code"],
               output="", source="teacher")
    fs = glob.glob(f"{a.rollouts}/**/{a.task_id}.json", recursive=True)
    traj = Trajectory.load(fs[0])
    est = estimate_q(traj, k, act, n=1, max_steps=a.max_steps, workers=1,
                     model_name=a.alias, harness_suffix="", hook_spec=[])
    print(json.dumps({"task_id": a.task_id, "k": k, "q": est.q, "n": est.n,
                      "errors": est.errors,
                      "cont_success": [bool(c.success) for c in est.continuations],
                      "cont_stop": [c.stop_reason for c in est.continuations],
                      "code": act.code[:200]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
