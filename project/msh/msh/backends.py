"""Real backends for the full MSH pipeline.

These adapters are intentionally lazy: importing this module does not start
vLLM, AppWorld, a teacher call or a training job.  A runner inside a GPU
allocation can compose them; CPU tests use fakes.

``AppWorldBackend`` uses one process per task because AppWorld's IPython shell
and freezegun are not thread-safe.  The student can be a vLLM LoRA module, so
the same server can serve theta0/theta1 for the 2×2 evaluation.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from msh.component_eval import TaskOutcomes
from msh.config import PROJECT_ROOT
from msh.harness import DeploymentHarness, RecoveryHook
from msh.round import ModelUpdate
from msh.trace import Trajectory


def _rollout_one(payload: dict) -> dict:
    task_id = payload["task_id"]
    harness_dict = payload.get("harness") or {}
    max_steps = int(payload.get("max_steps", 40))
    seed = int(payload.get("seed", 100))
    model_name = payload.get("model_name") or None
    from msh.agent import ReactCodeAgent
    from msh.students import student

    try:
        h = DeploymentHarness.from_dict(harness_dict)
        hook = RecoveryHook(h.hook_spec(task_id)) if h.hook_spec(task_id) else None
        pol, cm = student(model_name=model_name)
        tr = ReactCodeAgent(
            max_steps=max_steps,
            harness_suffix=h.prompt_suffix(task_id),
            obs_hook=hook,
        ).run_episode(task_id, pol, student_name="vllm", seed=seed)
        tr.meta["student_usage"] = cm.meter.as_dict()
        return tr.to_json()
    except Exception as e:  # keep the batch going; record a failed trajectory
        tr = Trajectory(task_id=task_id, harness_id="H0", student="vllm", seed=seed,
                        success=False, stop_reason="error", meta={"error": repr(e)[:500]})
        return tr.to_json()


@dataclass
class RolloutBackend:
    max_steps: int = 40
    seed: int = 100
    workers: int = 4
    model_name: str | None = None

    def rollout(self, tasks: list[str], harness: DeploymentHarness,
                model_name: str | None = None) -> list[Trajectory]:
        payloads = [{"task_id": t, "harness": harness.to_dict(), "max_steps": self.max_steps,
                     "seed": self.seed, "model_name": model_name or self.model_name} for t in tasks]
        out: list[Trajectory] = []
        with ProcessPoolExecutor(max_workers=self.workers, max_tasks_per_child=1) as ex:
            futs = [ex.submit(_rollout_one, p) for p in payloads]
            for f in as_completed(futs):
                out.append(Trajectory.from_json(f.result()))
        return out

    def outcomes(self, tasks: list[str], harness: DeploymentHarness) -> TaskOutcomes:
        trajs = self.rollout(tasks, harness)
        by_id = {t.task_id: t for t in trajs}
        success = [1 if by_id.get(t) and by_id[t].success else 0 for t in tasks]
        cost = {"env_steps": sum(len(t.steps) for t in trajs), "rollouts": len(trajs)}
        return TaskOutcomes(tasks, success, cost)


@dataclass
class RepairBackend:
    teacher: object
    scorer: object | None = None
    model_name: str | None = None
    beta: float = 0.5
    m: int = 4
    n: int = 4
    max_steps: int = 40
    max_levels_after_first: int = 1
    workers: int = 4
    iterative: bool = False
    teaching_version: object | None = None

    def __post_init__(self):
        from msh.repair import Repairer
        from msh.students import student

        def policy_factory():
            return student(model_name=self.model_name)[0]

        self._repairer = Repairer(
            self.teacher, self.scorer, policy_factory,
            beta=self.beta, m=self.m, n=self.n, max_steps=self.max_steps,
            max_levels_after_first=self.max_levels_after_first, workers=self.workers,
            teaching_version=self.teaching_version, model_name=self.model_name,
        )

    def __call__(self, traj: Trajectory):
        if self.iterative:
            return self._repairer.repair_iterative(traj)
        return self._repairer.repair(traj)


@dataclass
class EvaluationBackend:
    rollout: RolloutBackend
    split_ids: dict[str, list[str]] = field(default_factory=dict)
    model_name_for: object | None = None  # theta_path -> served LoRA alias

    def _ids(self, split: str) -> list[str]:
        if split in self.split_ids:
            return self.split_ids[split]
        from msh.splits import load_splits
        manifest = load_splits()
        return list(manifest[split])

    def evaluate(self, theta_path: str, harness: DeploymentHarness, split: str) -> dict:
        ids = self._ids(split)
        alias = self.model_name_for(theta_path) if callable(self.model_name_for) else None
        trajs = self.rollout.rollout(ids, harness, model_name=alias)
        records = {t.task_id: t.to_json() for t in trajs}
        from scripts.evaluate import _metrics
        metrics = _metrics(records, ids)
        metrics["theta_path"] = theta_path
        return metrics

    def outcomes(self, harness: DeploymentHarness, ids: list[str],
                 model_name: str | None = None) -> TaskOutcomes:
        return self.rollout.outcomes(ids, harness, model_name=model_name)


@dataclass
class SubprocessTrainingBackend:
    """Build a round's SFT JSONL and train it in a subprocess.

    The subprocess is expected to run inside the GPU allocation; this adapter
    is not called by any CPU test.
    """

    python: str
    warmstart_path: str
    out_root: str
    base_model: str = ""
    init_adapter: str = ""
    epochs: float = 1.0
    max_length: int = 12288
    tw: float = 1.0
    repeat: int = 1
    harness: DeploymentHarness | None = None
    cluster_by_task: dict[str, str] = field(default_factory=dict)

    def __call__(self, repairs: list[dict], routing: dict[str, str], base_theta: str) -> ModelUpdate:
        from msh.sft_data import build_round_data

        out_dir = Path(self.out_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        data_path = out_dir / "round_mix.jsonl"
        summary = build_round_data(self.warmstart_path, repairs, self.harness,
                                   self.cluster_by_task, data_path, tw=self.tw,
                                   repeat=self.repeat, max_steps=40)
        out_adapter = str(out_dir / "adapter")
        cmd = [self.python, "-m", "scripts.train_sft", "--data", str(data_path),
               "--out", out_adapter, "--epochs", str(self.epochs),
               "--max-length", str(self.max_length)]
        if self.base_model:
            cmd += ["--model", self.base_model]
        if self.init_adapter:
            cmd += ["--init-adapter", self.init_adapter]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True,
                              capture_output=True, env=dict(os.environ))
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            return ModelUpdate(theta_path=base_theta, accepted=False,
                               reason=f"train failed: {proc.stderr[-500:]}",
                               cost={"train_gpu_seconds": elapsed})
        return ModelUpdate(theta_path=out_adapter, accepted=True,
                           metrics={"data": summary, "stdout_tail": proc.stdout[-1000:]},
                           cost={"train_gpu_seconds": elapsed})


@dataclass
class TeachingEvaluationBackend:
    """Evaluate a TeachingVersion on a fixed dev_val failure set.

    ``repair_factory(version)`` must return a callable ``Trajectory ->
    RepairResult`` (typically a Repairer constructed with
    ``teaching_version=version``).  Failures are fixed within a round; the
    teaching harness is not allowed to pick its own easier states.
    """

    failures: list[Trajectory]
    repair_factory: object
    kappa_max: float | None = None
    lam: float = 0.5
    last_repairs: list[dict] | None = None

    def __call__(self, version, split: str = "dev_val"):
        from msh.teaching_eval import evaluate_repairs
        repair = self.repair_factory(version)
        repairs = []
        for tr in self.failures:
            r = repair(tr)
            repairs.append(r.to_json() if hasattr(r, "to_json") else dict(r))
        self.last_repairs = repairs
        return evaluate_repairs(repairs, kappa_max=self.kappa_max, lam=self.lam)
