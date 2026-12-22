"""Counterfactual continuation (plan_P0 T4, v0.3.1 §4.2).

Q_hat(s_k, a) = fraction of n unaided student continuations that succeed after
replaying the prefix steps[:k] and executing action `a` at step k.
Each continuation is a fresh AppWorld episode (reset + replay), run in its own
process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from msh.agent import extract_code
from msh.trace import Step, Trajectory


@dataclass
class QEstimate:
    k: int
    n: int
    successes: int
    continuations: list[Trajectory] = field(default_factory=list)
    errors: int = 0

    @property
    def q(self) -> float:
        # Timeouts/crashes are failed continuations, not missing data: dropping
        # them would turn "1 success + 3 timeouts" into Q=1.0.
        total = self.n + self.errors
        return self.successes / total if total else 0.0


def make_step(index: int, action_text: str, source: str, help_level: int | None = None, help_text: str | None = None) -> Step:
    code, text = extract_code(action_text)
    return Step(index=index, assistant=text, code=code, output="", source=source, help_level=help_level, help_text=help_text)


import os as _os
import sys as _sys

# Same interpreter as the parent unless overridden (keeps the project portable across machines).
WORKER_PY = _os.environ.get("MSH_PYTHON", _sys.executable)


def _continue(task_id: str, prefix: list[Step], max_steps: int, seed: int, temperature: float | None,
              wall_limit: float = 480.0, hard_timeout: float = 720.0,
              model_name: str | None = None, harness_suffix: str = "",
              hook_spec: list[dict] | None = None,
              before_action_spec: list[dict] | None = None) -> Trajectory | None:
    """Run one continuation in a subprocess that is killed after `hard_timeout` seconds.

    ``harness_suffix`` / ``hook_spec`` must match the deployment harness the
    repair is verified under: measuring Q_hat under H0 while the component is
    deployed under H_t compares two different systems.
    """
    import json, os, subprocess, tempfile
    from dataclasses import asdict

    from msh.config import PROJECT_ROOT, TMP_ROOT

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    fd, out = tempfile.mkstemp(suffix=".json", prefix="cont_", dir=str(TMP_ROOT))
    os.close(fd)
    job = {"task_id": task_id, "prefix": [asdict(p) for p in prefix], "max_steps": max_steps, "seed": seed,
           "temperature": temperature, "wall_limit": wall_limit, "model_name": model_name,
           "harness_suffix": harness_suffix, "hook_spec": hook_spec or [],
           "before_action_spec": before_action_spec or [],
           "out": out}
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    try:
        subprocess.run([WORKER_PY, "-m", "msh.worker"], input=json.dumps(job), text=True, cwd=str(PROJECT_ROOT),
                       env=env, timeout=hard_timeout, capture_output=True)
        if os.path.getsize(out) == 0:
            return None
        return Trajectory.load(out)
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return None
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


def estimate_q(
    traj: Trajectory,
    k: int,
    action: Step,
    n: int = 4,
    max_steps: int = 30,
    workers: int = 4,
    temperature: float | None = 1.0,
    pool=None,
    model_name: str | None = None,
    harness_suffix: str = "",
    hook_spec: list[dict] | None = None,
    before_action_spec: list[dict] | None = None,
) -> QEstimate:
    """Replay traj.steps[:k], execute `action` at step k, then n unaided continuations (parallel subprocesses)."""
    from concurrent.futures import ThreadPoolExecutor

    prefix = list(traj.steps[:k]) + [Step(**{**action.__dict__, "index": k})]
    with ThreadPoolExecutor(min(workers, n)) as ex:
        outs = list(ex.map(lambda _: _continue(traj.task_id, prefix, max_steps, traj.seed, temperature,
                                 model_name=model_name, harness_suffix=harness_suffix,
                                 hook_spec=hook_spec,
                                 before_action_spec=before_action_spec), range(n)))
    conts = [o for o in outs if o is not None]
    return QEstimate(k=k, n=len(conts), successes=sum(bool(o.success) for o in conts), continuations=conts, errors=n - len(conts))


def first_success(est: QEstimate) -> Trajectory | None:
    for t in est.continuations:
        if t.success:
            return t
    return None


def accepted(est: QEstimate, beta: float) -> bool:
    return est.n > 0 and est.q >= beta


def steps_text(steps: Sequence[Step], max_chars: int = 1200) -> str:
    """Compact rendering of a trajectory for teacher prompts (no tests / answers)."""
    lines = []
    for s in steps:
        out = s.output if len(s.output) <= max_chars else s.output[:max_chars] + "\n...[truncated]"
        lines.append(f"### Step {s.index}\n```python\n{s.code}\n```\nOutput:\n```\n{out}\n```")
    return "\n\n".join(lines)
