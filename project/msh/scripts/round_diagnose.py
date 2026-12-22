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
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--n-cont", type=int, default=4, dest="n_cont")
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "runs" / "full"))
    ap.add_argument("--description", default="MSH full round diagnosis")
    ap.add_argument("--panel", default="", help="panel.json from scripts/select_panel.py")
    ap.add_argument("--kappa-max", type=float, default=0.5)
    ap.add_argument("--ell-max", type=float, default=None,
                    help="two-stage ladder filter: drop candidate actions whose emission score "
                         "ell = -log pi_theta(a) exceeds this before estimating Q (m*n "
                         "continuations).  Makes a wide diagnostic panel affordable: an "
                         "action the student cannot emit is not internalisable anyway.")
    ap.add_argument("--selection", default="kappa",
                    choices=["kappa", "dependence", "rarity", "level"])
    ap.add_argument("--full-ladder", action="store_true",
                    help="run all five levels (needed when several arms share this run)")
    ap.add_argument("--export-all-levels", action="store_true",
                    help="store the spliced trajectory of every accepted level")
    ap.add_argument("--verify-all-levels", action="store_true",
                    help="replay-verify every exported level, not just the chosen one")
    ap.add_argument("--continuation-extra", type=int, default=0,
                    help="extra steps after the repaired step; 0 = deployment budget")
    ap.add_argument("--iterative", action="store_true")
    ap.add_argument("--max-fix", type=int, default=3)
    ap.add_argument("--rollout-dir", default="",
                    help="persist every rollout episode here (resume + failure dir for baselines)")
    ap.add_argument("--rollout-seed", type=int, default=100,
                    help="environment rollout seed; pair with MSH_VLLM_SEED for kappa repeats")
    ap.add_argument("--teaching-json", default="",
                    help="teaching version produced by round_teach; used for this diagnosis")
    a = ap.parse_args()

    if a.panel:
        panel = json.loads(Path(a.panel).read_text())
        ids = list(panel.get("task_ids", []))
    elif a.task_ids:
        ids = [x for x in a.task_ids.split(",") if x]
    else:
        from msh.splits import load_splits
        manifest = load_splits()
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
    roll = RolloutBackend(max_steps=a.max_steps, workers=a.workers, model_name=a.alias,
                          seed=a.rollout_seed, out_dir=a.rollout_dir or None)
    teaching_version = None
    if a.teaching_json:
        from msh.teaching import TeachingVersion
        teaching_version = TeachingVersion(**json.loads(Path(a.teaching_json).read_text()))
    repair = RepairBackend(teacher, scorer, model_name=a.alias, beta=a.beta, m=a.m, n=a.n_cont,
                           max_steps=a.max_steps, workers=a.workers,
                           teaching_version=teaching_version,
                           harness_suffix=harness.prompt_suffix(),
                           hook_spec=harness.hook_spec(),
                           before_action_spec=harness.before_action_spec(),
                           kappa_max=None, selection=a.selection, ell_max=a.ell_max,
                           full_ladder=a.full_ladder,
                           export_all_levels=a.export_all_levels,
                           verify_all_levels=a.verify_all_levels,
                           continuation_extra=a.continuation_extra,
                           iterative=a.iterative, max_fix=a.max_fix)
    be = PipelineBackends(train_tasks=ids, rollout=roll.rollout, repair=repair, teacher=teacher)
    p = MSHPipeline(be, RoundConfig(kappa_max=a.kappa_max, n_min=3))
    diag = p.diagnose(state, p.cfg)
    routing = diag.profile.route(p.cfg.kappa_max,
                                 allow_unmeasured_externalize=p.cfg.allow_unmeasured_externalize)
    state_routes = diag.profile.state_routes(diag.repairs, p.cfg.kappa_max)
    store.write_round_json(run_id, a.round, "catalog.json", diag.catalog.to_dict())
    store.write_round_json(run_id, a.round, "profile.json", diag.profile.table(p.cfg.kappa_max))
    store.write_round_json(run_id, a.round, "routing.json", routing)
    store.write_round_json(run_id, a.round, "state_routes.json", state_routes)
    store.write_round_json(run_id, a.round, "repairs.json", diag.repairs)
    store.write_round_json(run_id, a.round, "diagnosis.json", {
        "run_id": run_id, "round": a.round, "split": a.split, "tasks": ids,
        "n_failures": len(diag.failures), "routing": routing,
        "n_state_internalize": sum(1 for v in state_routes.values() if v == "internalize"),
        "cost": diag.cost,
    })
    print(json.dumps({"run_id": run_id, "round": a.round, "failures": len(diag.failures),
                      "routing": routing, "cost": diag.cost}, ensure_ascii=False))


if __name__ == "__main__":
    main()
