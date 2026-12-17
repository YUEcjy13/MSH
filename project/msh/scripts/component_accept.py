"""Paired dev_sel acceptance for one externalization candidate.

Runs H0 and H0+candidate with the same student alias and the same task list,
then writes an EvalComparison.  This is the only step allowed to accept a
component; repair-rate evidence from the source cluster is not enough.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.backends import RolloutBackend
from msh.component_eval import compare_outcomes
from msh.externalize import ComponentCandidate, EvalComparison, Externalizer
from msh.harness import DeploymentHarness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--candidate-json", required=True)
    ap.add_argument("--task-ids", required=True, help="comma-separated dev_sel ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()

    cand = ComponentCandidate.from_dict(json.loads(Path(a.candidate_json).read_text()))
    ids = [x for x in a.task_ids.split(",") if x]
    rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed, model_name=a.alias)
    h0 = DeploymentHarness(harness_id="H0")
    h1 = DeploymentHarness.from_dict(h0.to_dict())
    h1.add(cand.to_component(active=True))
    base = rb.outcomes(ids, h0)
    test = rb.outcomes(ids, h1)
    comp = compare_outcomes(base, test)
    ok, why = Externalizer.decide(cand, comp)
    out = {"candidate": cand.to_dict(), "comparison": comp.__dict__, "accepted": ok, "reason": why}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "candidate"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
