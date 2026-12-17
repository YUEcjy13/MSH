"""Evolve the teaching harness on the current dev_val failure set.

One-edit proposals; accept only when Cov - lambda*kappa improves with a paired
bootstrap lower bound > 0 and no leakage.  The teacher model is not trained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.backends import TeachingEvaluationBackend
from msh.kappa import VLLMScorer
from msh.llm import ChatModel
from msh.repair import Repairer
from msh.students import student
from msh.teaching import TeachingVersion
from msh.teaching_evolution import TeacherProposer, TeachingEvolution, diagnostics_from_repairs
from msh.trace import Trajectory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--devval-dir", default="")
    ap.add_argument("--teaching-json", default="")
    ap.add_argument("--repairs", default="")
    ap.add_argument("--kappa-max", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--max-proposals", type=int, default=3)
    ap.add_argument("--m", type=int, default=4, help="candidate actions per repair (lower for API concurrency)")
    ap.add_argument("--n", type=int, default=4, help="continuations per candidate (lower for API concurrency)")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-root", default="")
    a = ap.parse_args()

    store = ArtifactStore(a.out_root or None)
    rd = store.round_dir(a.run_id, a.round)
    dev = json.loads((Path(a.devval_dir) / "devval.json").read_text()) if a.devval_dir else \
        store.read_json(a.run_id, f"round_{a.round:03d}/devval.json")
    ddir = Path(a.devval_dir) if a.devval_dir else Path(dev["dir"])
    failures = []
    for tid in dev["failures"]:
        p = ddir / f"{tid}.json"
        if p.exists():
            failures.append(Trajectory.load(p))
    if not failures:
        raise SystemExit("no dev_val failures to teach on")

    old = TeachingVersion.load(a.teaching_json) if a.teaching_json else TeachingVersion()
    repairs = json.loads(Path(a.repairs).read_text()) if a.repairs else \
        store.read_json(a.run_id, f"round_{a.round:03d}/repairs.json") or []
    teacher = ChatModel()
    scorer = VLLMScorer(model_name=a.alias)

    def repair_factory(version: TeachingVersion):
        repairer = Repairer(teacher, scorer, lambda: student(model_name=a.alias)[0],
                            kappa_max=a.kappa_max, max_steps=a.max_steps,
                            m=a.m, n=a.n, workers=a.workers,
                            teaching_version=version, model_name=a.alias)
        return lambda traj: repairer.repair(traj)

    evaluator = TeachingEvaluationBackend(failures, repair_factory, kappa_max=a.kappa_max, lam=a.lam)
    old_eval = evaluator(old, "dev_val")
    # GEPA diagnostics must come from the same S_val, not from the train
    # diagnosis set: otherwise the proposal sees a different task distribution.
    diag = diagnostics_from_repairs(evaluator.last_repairs or repairs, a.kappa_max)
    proposer = TeacherProposer(teacher)

    def diagnose_fn(_v):
        return diag

    def propose_fn(v, d):
        return proposer.propose(v, d)

    def evaluate_fn(v):
        return evaluator(v, "dev_val")

    ev = TeachingEvolution(lam=a.lam, kappa_max=a.kappa_max)
    new_version, new_eval, history, archive = ev.step(
        old, old_eval, diagnose_fn, propose_fn, evaluate_fn,
        round_index=a.round, max_proposals=a.max_proposals,
    )
    store.write_round_json(a.run_id, a.round, "teaching.json", new_version.to_dict())
    store.write_round_json(a.run_id, a.round, "teaching_eval.json", {
        "old": {"coverage": old_eval.coverage, "kappa_bar": old_eval.kappa_bar, "leak": old_eval.leak},
        "new": {"coverage": new_eval.coverage, "kappa_bar": new_eval.kappa_bar, "leak": new_eval.leak},
    })
    store.write_round_json(a.run_id, a.round, "teaching_events.json", history)
    print(json.dumps({"old_version": old.version, "new_version": new_version.version,
                      "old": {"coverage": old_eval.coverage, "kappa_bar": old_eval.kappa_bar},
                      "new": {"coverage": new_eval.coverage, "kappa_bar": new_eval.kappa_bar},
                      "accepted_events": sum(1 for h in history if h["accepted"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
