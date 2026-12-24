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

    # Configuration errors (e.g. MSH_STUDENT=api with a vLLM alias) must abort
    # the batch loudly instead of being turned into "the model failed".
    pol, cm = student(model_name=model_name, seed=seed)

    try:
        h = DeploymentHarness.from_dict(harness_dict)

        before_hook = None
        # The rollout is for exactly this task, so apply the component scope
        # here; task_features that depend on the instruction still cannot be
        # resolved before the world is opened (they are empty on current
        # candidates, and hook_spec has the same limitation).
        before_spec = h.before_action_spec(task_id=task_id)
        if before_spec:
            from msh.harness import BeforeActionHook
            before_hook = BeforeActionHook(before_spec)

        def resolve(task_id: str, instruction: str):
            spec = h.hook_spec(task_id, instruction)
            return h.prompt_suffix(task_id, instruction), (RecoveryHook(spec) if spec else None)

        tr = ReactCodeAgent(max_steps=max_steps, harness_resolver=resolve,
                            before_action_hook=before_hook,
                            prompt_text=h.prompt_template).run_episode(
            task_id, pol, student_name="vllm", seed=seed)
        if before_hook is not None:
            tr.meta["before_action"] = before_hook.stats()
        tr.meta["student_usage"] = cm.meter.as_dict()
        return tr.to_json()
    except Exception as e:  # keep the batch going; record a failed trajectory
        tr = Trajectory(task_id=task_id, harness_id=str(harness_dict.get("harness_id") or "H0"),
                        student="vllm", seed=seed,
                        success=False, stop_reason="error", meta={"error": repr(e)[:500]})
        return tr.to_json()


@dataclass
class RolloutBackend:
    max_steps: int = 40
    seed: int = 100
    workers: int = 4
    model_name: str | None = None
    repeat_seed_stride: int = 1000
    out_dir: str | None = None

    def rollout(self, tasks: list[str], harness: DeploymentHarness,
                model_name: str | None = None, seed: int | None = None,
                out_dir: str | None = None) -> list[Trajectory]:
        """Roll out ``tasks``; with ``out_dir`` every finished episode is written
        immediately and already-present tasks are reloaded instead of re-run.

        Persisting per task is what makes a multi-hour stage resumable, and it
        is also what the external baselines (PSP / Harness-Zero) need: they
        consume a directory of failure trajectories.
        """
        out_dir = out_dir or self.out_dir
        out: list[Trajectory] = []
        todo = list(tasks)
        use_seed = self.seed if seed is None else seed
        alias = model_name or self.model_name or "default"
        if out_dir:
            # Namespace by model alias, harness and seed: reusing a file from a
            # different arm/harness/seed would silently mix systems.
            d = Path(out_dir) / f"{alias}__{harness.harness_id}__seed{use_seed}"
            d.mkdir(parents=True, exist_ok=True)
            todo = []
            for t in tasks:
                p = d / f"{t}.json"
                if p.exists():
                    try:
                        out.append(Trajectory.load(p))
                        continue
                    except Exception:
                        p.unlink(missing_ok=True)
                todo.append(t)
        payloads = [{"task_id": t, "harness": harness.to_dict(), "max_steps": self.max_steps,
                     "seed": use_seed, "model_name": model_name or self.model_name} for t in todo]
        with ProcessPoolExecutor(max_workers=self.workers, max_tasks_per_child=1) as ex:
            futs = [ex.submit(_rollout_one, p) for p in payloads]
            for f in as_completed(futs):
                tr = Trajectory.from_json(f.result())
                if out_dir:
                    tr.save(d / f"{tr.task_id}.json")
                out.append(tr)
        return sorted(out, key=lambda t: t.task_id)

    def rollout_repeats(self, tasks: list[str], harness: DeploymentHarness,
                        repeats: int = 1, model_name: str | None = None,
                        out_dir: str | None = None) -> dict[str, list[Trajectory]]:
        """Run every task ``repeats`` times with distinct seeds.

        Repeating the same tasks is the cheapest way to shrink the paired
        standard error: on the A-line pilot the discordance between two runs of
        the *same* model was ~0.37 and almost all of it was sampling noise, so
        averaging k rollouts per task divides that component by k while adding
        tasks only helps if new tasks are available.
        """
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        by_task: dict[str, list[Trajectory]] = {t: [] for t in tasks}
        for r in range(repeats):
            # each repeat lands in its own seed namespace inside out_dir
            for tr in self.rollout(tasks, harness, model_name=model_name,
                                   seed=self.seed + r * self.repeat_seed_stride,
                                   out_dir=out_dir):
                by_task.setdefault(tr.task_id, []).append(tr)
        return by_task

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
    kappa_max: float | None = None
    selection: str = "kappa"
    full_ladder: bool = False
    export_all_levels: bool = False
    verify_all_levels: bool = False
    continuation_extra: int = 15
    harness_suffix: str = ""
    hook_spec: list[dict] | None = None
    before_action_spec: list[dict] | None = None
    max_fix: int = 3
    # Two-stage ladder: drop candidate actions with ell = -log pi_theta(a) above
    # this *before* paying m*n continuations for estimate_q.
    ell_max: float | None = None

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
            kappa_max=self.kappa_max, selection=self.selection,
            ell_max=self.ell_max,
            full_ladder=self.full_ladder, export_all_levels=self.export_all_levels,
            verify_all_levels=self.verify_all_levels,
            continuation_extra=self.continuation_extra,
            harness_suffix=self.harness_suffix,
            verify_harness_suffix=self.harness_suffix,
            hook_spec=self.hook_spec,
            before_action_spec=self.before_action_spec,
        )

    def __call__(self, traj: Trajectory):
        if self.iterative:
            return self._repairer.repair_iterative(traj, max_fix=self.max_fix)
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
    seed: int = 20261214
    lr: float = 1e-4
    batch_size: int = 1
    grad_accum: int = 8
    arm: str = "msh"

    def __call__(self, repairs: list[dict], routing: dict[str, str], base_theta: str) -> ModelUpdate:
        from msh.sft_data import build_round_data

        out_dir = Path(self.out_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        data_path = out_dir / "round_mix.jsonl"
        try:
            summary = build_round_data(self.warmstart_path, repairs, self.harness,
                                       self.cluster_by_task, data_path, tw=self.tw,
                                       repeat=self.repeat, max_steps=40)
        except RuntimeError as e:
            # No usable MSH data: fail loudly instead of training the warm-only
            # control under an MSH arm name.
            return ModelUpdate(theta_path=base_theta, accepted=False,
                               reason=f"data build refused: {e}"[:500],
                               cost={"train_gpu_seconds": 0.0})
        out_adapter = str(out_dir / "adapter")
        cmd = [self.python, "-m", "scripts.train_sft", "--data", str(data_path),
               "--out", out_adapter, "--epochs", str(self.epochs),
               "--max-length", str(self.max_length),
               "--seed", str(self.seed), "--lr", str(self.lr),
               "--batch-size", str(self.batch_size), "--grad-accum", str(self.grad_accum)]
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
                           metrics={"arm": self.arm, "seed": self.seed, "lr": self.lr,
                                    "data": summary, "stdout_tail": proc.stdout[-1000:]},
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
