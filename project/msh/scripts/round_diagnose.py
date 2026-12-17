"""One diagnosis stage of a full MSH round.

Requires a running vLLM server (the student alias) and teacher API access.
It runs H0/current-harness rollouts on the chosen tasks, repairs failures,
builds the cluster catalog/profile, and writes the round artifacts.  It does
not train or evaluate dev_sel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.backends import RepairBackend, RolloutBackend
from msh.config import PROJECT_ROOT
from msh.harness import DeploymentHarness
from msh.llm import ChatModel
from msh.pipeline import MSHPipeline, PipelineBackends
from msh.round import RoundConfig, RoundState


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--alias", required=True, help="vLLM model alias for the student")
    ap.add_argument("--split", default="train")
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--harness-json", default="")
    ap.add_argument("--teaching-json", default="")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--n-cont", type=int, default=4, dest="n_cont")
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "runs" / "full"))
    ap.add_argument("--description", default="MSH full round diagnosis")
    a = ap.parse_args()

    if a.task_ids:
        ids = [x for x in a.task_ids.split(",") if x]
    else:
        manifest = json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())
        ids = list(manifest[a.split])
        if a.n:
            ids = ids[:a.n]

    store = ArtifactStore(a.out_root)
    if a.run_id:
        manifest = store.read_json(a.run_id, "manifest.json")
        if not manifest:
            raise SystemExit(f"run not found: {a.run_id}")
        run_id = a.run_id
    else:
        m = store.create_run(a.description, {"split": a.split, "n": len(ids)})
        run_id = m.run_id
        manifest = store.read_json(run_id, "manifest.json")

    harness = DeploymentHarness.load(a.harness_json) if a.harness_json else DeploymentHarness()
    state = RoundState(run_id=run_id, round_index=a.round, harness=harness)
    teacher = ChatModel()
    from msh.kappa import VLLMScorer
    scorer = VLLMScorer(model_name=a.alias)
    roll = RolloutBackend(max_steps=a.max_steps, workers=a.workers, model_name=a.alias)
    repair = RepairBackend(teacher, scorer, model_name=a.alias, beta=a.beta, m=a.m, n=a.n_cont,
                           max_steps=a.max_steps, workers=a.workers)
    be = PipelineBackends(train_tasks=ids, rollout=roll.rollout, repair=repair, teacher=teacher)
    p = MSHPipeline(be, RoundConfig(kappa_max=0.5, n_min=3))
    diag = p.diagnose(state, p.cfg)
    routing = diag.profile.route(p.cfg.kappa_max)
    store.write_round_json(run_id, a.round, "catalog.json", diag.catalog.to_dict())
    store.write_round_json(run_id, a.round, "profile.json", diag.profile.table(p.cfg.kappa_max))
    store.write_round_json(run_id, a.round, "routing.json", routing)
    store.write_round_json(run_id, a.round, "repairs.json", diag.repairs)
    store.write_round_json(run_id, a.round, "diagnosis.json", {
        "run_id": run_id, "round": a.round, "split": a.split, "tasks": ids,
        "n_failures": len(diag.failures), "routing": routing,
        "cost": diag.cost,
    })
    print(json.dumps({"run_id": run_id, "round": a.round, "failures": len(diag.failures),
                      "routing": routing, "cost": diag.cost}, ensure_ascii=False))


if __name__ == "__main__":
    main()
