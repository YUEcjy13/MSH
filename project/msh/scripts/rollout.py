"""Batch rollouts of the student under H_0 (plan_P0 T2).

Usage:
  python -m scripts.rollout --split train --n 30 --workers 4 --out runs/rollout_train_r0
Each task runs in its own process (AppWorld uses a global IPython shell and
freezegun, so threads are not safe).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from msh.config import PROJECT_ROOT


def select_ids(ids: list[str], n: int, per_scenario: int = 0, rotate_tasks: bool = False) -> list[str]:
    """Select ``n`` task ids in manifest order.

    ``per_scenario`` > 0 draws at most that many tasks from each scenario
    (task id prefix before ``_``) instead of taking the first ``n`` tasks,
    which for AppWorld would otherwise all come from the first few scenarios.

    ``rotate_tasks`` starts each successive scenario at a different task
    index (``scenario_index % len(tasks)``).  With one task per scenario this
    covers ``_1``, ``_2`` and ``_3`` instead of always taking ``_1``, which in
    AppWorld tends to be the easiest variant.
    """
    if per_scenario <= 0:
        return ids[:n]
    groups: dict[str, list[str]] = {}
    for tid in ids:
        groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
    picked: list[str] = []
    for si, ts in enumerate(groups.values()):
        start = si % len(ts) if rotate_tasks else 0
        for j in range(min(per_scenario, len(ts))):
            picked.append(ts[(start + j) % len(ts)])
            if len(picked) >= n:
                return picked
    return picked


def _one(task_id: str, out_dir: str, max_steps: int, seed: int, harness_suffix: str = "",
         hook_spec: list[dict] | None = None, harness_dict: dict | None = None) -> dict:
    import os

    from msh.agent import ReactCodeAgent
    from msh.harness import DeploymentHarness, RecoveryHook
    from msh.students import student

    backend = os.environ.get("MSH_STUDENT", "api")
    pol, cm = student()
    resolver = None
    if harness_dict is not None:
        h = DeploymentHarness.from_dict(harness_dict)

        def resolver(task_id_: str, instruction: str):
            spec = h.hook_spec(task_id_, instruction)
            return h.prompt_suffix(task_id_, instruction), (RecoveryHook(spec) if spec else None)

    obs_hook = RecoveryHook(hook_spec) if hook_spec else None
    t0 = time.perf_counter()
    try:
        tr = ReactCodeAgent(max_steps=max_steps, harness_suffix=harness_suffix,
                            obs_hook=obs_hook, harness_resolver=resolver).run_episode(
            task_id, pol, student_name=f"{backend}", seed=seed)
    except Exception as e:  # keep the batch going; record the failure
        return {"task_id": task_id, "error": repr(e)[:500]}
    tr.meta["wall_seconds"] = round(time.perf_counter() - t0, 1)
    tr.meta["student_usage"] = cm.meter.as_dict()
    tr.save(Path(out_dir) / f"{task_id}.json")
    return {"task_id": task_id, "success": tr.success, "steps": len(tr.steps), "stop": tr.stop_reason,
            "wall": tr.meta["wall_seconds"], "prompt_tokens": cm.meter.prompt_tokens, "completion_tokens": cm.meter.completion_tokens}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-scenario", type=int, default=0,
                    help="draw at most this many tasks per scenario (0 = first n in manifest order)")
    ap.add_argument("--rotate-tasks", action="store_true",
                    help="with --per-scenario, rotate the starting task index across scenarios")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--task-ids", default="", help="comma-separated ids; overrides --n/--per-scenario")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--student", default=os.environ.get("MSH_STUDENT", "api"), choices=["api", "vllm"])
    ap.add_argument("--vllm-base-url", default=os.environ.get("MSH_VLLM_BASE_URL", ""))
    ap.add_argument("--vllm-model-name", default=os.environ.get("MSH_VLLM_MODEL_NAME", ""))
    ap.add_argument("--harness-json", default="", help="optional DeploymentHarness JSON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["MSH_STUDENT"] = a.student
    if a.vllm_base_url:
        os.environ["MSH_VLLM_BASE_URL"] = a.vllm_base_url
    if a.vllm_model_name:
        os.environ["MSH_VLLM_MODEL_NAME"] = a.vllm_model_name
    harness_suffix = ""
    hook_spec = []
    harness_dict = None
    if a.harness_json:
        from msh.harness import DeploymentHarness
        h = DeploymentHarness.load(a.harness_json)
        harness_dict = h.to_dict()
        harness_suffix = h.prompt_suffix()
        hook_spec = h.hook_spec()
    if a.task_ids:
        ids = [t for t in a.task_ids.split(",") if t]
    else:
        from msh.splits import load_splits
        ids = select_ids(load_splits()[a.split],
                         a.n, a.per_scenario, a.rotate_tasks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in ids if not (out / f"{t}.json").exists()]
    rows = []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(_one, t, str(out), a.max_steps, a.seed, harness_suffix, hook_spec,
                          harness_dict) for t in todo]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(out / "summary.jsonl", "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
