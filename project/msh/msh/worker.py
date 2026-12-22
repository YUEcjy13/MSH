"""Subprocess worker: run one AppWorld episode (replayed prefix + unaided student).

Invoked by msh.counterfactual with a hard wall-clock timeout so that a hung
episode (e.g. an infinite loop in agent code, a stalled API call) can always be
killed. Reads a JSON job from stdin, writes the trajectory JSON to the given path.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def main() -> None:
    job = json.loads(sys.stdin.read())
    from msh.agent import ReactCodeAgent
    from msh.students import student
    from msh.trace import Step

    backend = os.environ.get("MSH_STUDENT", "api")
    pol, cm = student(temperature=job.get("temperature"), model_name=job.get("model_name"))
    prefix = [Step(**s) for s in job["prefix"]]
    obs_hook = None
    if job.get("hook_spec"):
        from msh.harness import RecoveryHook
        obs_hook = RecoveryHook(job["hook_spec"])
    # The continuation must run under the same deployment harness as the
    # rollout being repaired, otherwise Q_hat measures a different system.
    before_hook = None
    if job.get("before_action_spec"):
        from msh.harness import BeforeActionHook
        before_hook = BeforeActionHook(job["before_action_spec"])
    tr = ReactCodeAgent(max_steps=job["max_steps"],
                        harness_suffix=job.get("harness_suffix", ""),
                        obs_hook=obs_hook,
                        before_action_hook=before_hook).run_episode(
        job["task_id"], pol, student_name=f"{backend}", prefix=prefix, seed=job["seed"],
        wall_limit=job.get("wall_limit"),
    )
    tr.meta["student_usage"] = cm.meter.as_dict()
    tr.save(job["out"])


if __name__ == "__main__":
    main()
