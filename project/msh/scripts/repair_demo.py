"""End-to-end MSH demo on failed training trajectories (plan_P0 T10).

  python -m scripts.repair_demo --src runs/rollout_train_r0 --n 3 --out runs/repair_demo_r0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--nq", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--scorer", default="Qwen3-0.6B", help="local HF model dir under rsi/model, or 'none'")
    ap.add_argument("--scorer-backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--max-ctx", type=int, default=6144, help="CPU-only context cap for HF kappa scoring")
    ap.add_argument("--student", default=os.environ.get("MSH_STUDENT", "api"), choices=["api", "vllm"])
    ap.add_argument("--vllm-base-url", default=os.environ.get("MSH_VLLM_BASE_URL", ""))
    ap.add_argument("--vllm-model-name", default=os.environ.get("MSH_VLLM_MODEL_NAME", ""))
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--kappa-max", type=float, default=None)
    ap.add_argument("--iterative", action="store_true", help="enable §4.7 iterative repair")
    ap.add_argument("--max-fix", type=int, default=3)
    ap.add_argument("--fixed-level", type=int, default=None, choices=[0, 1, 2, 3, 4],
                    help="baseline: only this help level (no MSH selection)")
    ap.add_argument("--random-level", action="store_true",
                    help="baseline: draw one help level uniformly per state (no MSH selection)")
    ap.add_argument("--random-seed", type=int, default=20261214)
    ap.add_argument("--ell-max", type=float, default=None,
                    help="two-stage ladder filter: drop candidate actions whose emission "
                         "score ell = -log pi_theta(a) exceeds this before estimating Q "
                         "(m*n continuations).  An action the student cannot emit is not "
                         "internalisable whatever its Q.")
    ap.add_argument("--selection", default="kappa", choices=["kappa", "dependence", "rarity", "level"],
                    help="selection signal among accepted levels; kappa is our method")
    ap.add_argument("--harness-json", default="", help="optional DeploymentHarness JSON")
    ap.add_argument("--only", default="", help="comma-separated task ids")
    ap.add_argument("--locator-effort", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--help-effort", default="low", choices=["low", "medium", "high"])
    a = ap.parse_args()

    os.environ["MSH_STUDENT"] = a.student
    if a.vllm_base_url:
        os.environ["MSH_VLLM_BASE_URL"] = a.vllm_base_url
    if a.vllm_model_name:
        os.environ["MSH_VLLM_MODEL_NAME"] = a.vllm_model_name

    from msh.config import MODEL_ROOT
    from msh.kappa import ActionScorer, VLLMScorer
    from msh.llm import ChatModel
    from msh.profile import HelpProfile
    from msh.repair import Repairer
    from msh.splice import verify_spliced
    from msh.students import student
    from msh.trace import Trajectory

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fails = []
    for p in sorted(glob.glob(f"{a.src}/*.json")):
        if p.endswith("summary.json"):
            continue
        t = Trajectory.load(p)
        if t.success is False and (not a.only or t.task_id in a.only.split(",")):
            fails.append(t)
    fails = fails[: a.n]
    teacher = ChatModel(reasoning_effort=a.locator_effort)
    help_teacher = (teacher if a.help_effort == a.locator_effort
                    else ChatModel(reasoning_effort=a.help_effort))
    if a.scorer == "none":
        scorer = None
    elif a.scorer_backend == "vllm":
        scorer = VLLMScorer()
    else:
        scorer = ActionScorer(str(MODEL_ROOT / a.scorer), max_context_tokens=a.max_ctx)
    harness_suffix = ""
    if a.harness_json:
        from msh.harness import DeploymentHarness
        harness_suffix = DeploymentHarness.load(a.harness_json).prompt_suffix()
    rep = Repairer(
        teacher, scorer, lambda: student(temperature=1.0)[0],
        beta=a.beta, m=a.m, n=a.nq, max_steps=a.max_steps,
        fixed_level=a.fixed_level, random_level=a.random_level,
        random_seed=a.random_seed, selection=a.selection, ell_max=a.ell_max,
        harness_suffix=harness_suffix, help_teacher=help_teacher,
        model_name=(a.vllm_model_name or None),
    )
    prof = HelpProfile()
    for t in fails:
        r = rep.repair_iterative(t, max_fix=a.max_fix) if a.iterative else rep.repair(t)
        rj = r.to_json()
        if r.status == "repaired":
            rj["verify"] = verify_spliced(Trajectory.from_json(r.spliced))
        (out / f"{t.task_id}.repair.json").write_text(json.dumps(rj, ensure_ascii=False, indent=1))
        prof.add(rj)
        print(json.dumps({"task": t.task_id, "status": r.status, "k_star": r.k_star, "category": r.category,
                          "level": r.chosen_level, "cands": r.candidates_tried,
                          "levels": [(l.level, l.n_accepted, l.n_sampled, (l.kappa or {}).get("kappa")) for l in r.levels],
                          "verify": rj.get("verify"), "wall": r.cost.get("wall_seconds")}, ensure_ascii=False), flush=True)
    prof.route(kappa_max=a.kappa_max if a.kappa_max is not None else 0.5)
    (out / "profile_table.json").write_text(json.dumps(prof.table(), ensure_ascii=False, indent=1))
    usage = teacher.meter.as_dict()
    if help_teacher is not teacher:
        usage = dict(usage)
        usage["help_teacher"] = help_teacher.meter.as_dict()
    (out / "teacher_usage.json").write_text(json.dumps(usage, indent=1))
    print(json.dumps(prof.table(), ensure_ascii=False))


if __name__ == "__main__":
    main()
