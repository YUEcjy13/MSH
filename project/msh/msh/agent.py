"""H_0: a minimal ReAct code agent for AppWorld, plus prefix replay.

The loop mirrors AppWorld's `simplified_react_code_agent` (experiments/code/
simplified/react_code_agent.py, Apache-2.0) and uses its official prompt
(prompts/react_code_agent_instructions.txt). We reimplement it because the
upstream agent package targets appworld 0.2.0.dev0, while the released
package/data we use is 0.1.3.post1 / data 0.1.0.

Key extra capability: `run_episode(prefix=...)` re-executes a recorded list of
assistant actions from the reset initial state before handing control to the
policy. This is how all counterfactual continuations are produced
(v0.3.1 §4.2): AppWorld's save/load_state only restores databases, not the
IPython namespace, so we never rely on mid-episode snapshots.
"""

from __future__ import annotations

import os

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from jinja2 import Template

from msh.config import DATA_ROOT, PROMPTS_ROOT, setup_appworld_root
from msh.trace import Step, Trajectory

# AppWorld freezes time via freezegun; keep a real clock for wall-clock limits.
import time as _time
_real_perf = _time.perf_counter

FULL_CODE = re.compile(r"```python\n(.*?)```", re.DOTALL)
PARTIAL_CODE = re.compile(r".*```python\n(.*)", re.DOTALL)


@dataclass
class PolicyOutput:
    content: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


Policy = Callable[[list[dict]], PolicyOutput]


def extract_code(text: str) -> tuple[str, str]:
    """Return (code, normalized assistant text). Keeps only the first full code block."""
    m = FULL_CODE.search(text)
    if m:
        return m.group(1).strip(), text[: m.end()]
    pm = PARTIAL_CODE.match(text)
    if pm:
        t = text if text.endswith("\n") else text + "\n"
        return pm.group(1).strip(), t + "```"
    return "", text


def text_to_messages(s: str) -> list[dict]:
    msgs: list[dict] = []
    last = 0
    for m in re.finditer(r"(USER|ASSISTANT|SYSTEM):\n", s, flags=re.IGNORECASE):
        if msgs:
            msgs[-1]["content"] = s[last : m.span()[0]]
        elif m.span()[0] != 0:
            raise ValueError("prompt start has no role")
        msgs.append({"role": m.group(1).lower(), "content": None})
        last = m.span()[1]
    msgs[-1]["content"] = s[last:]
    return msgs


def format_output(out: str) -> str:
    nl = "" if out.endswith("\n") else "\n"
    return "Output:\n```\n" + out + nl + "```\n\n"


class ReactCodeAgent:
    harness_id = "H0_react_code_v1"

    def __init__(self, prompt_file: str | Path = PROMPTS_ROOT / "react_code_agent_instructions.txt",
                 max_steps: int = 30, harness_suffix: str = "", reviewer=None, obs_hook=None,
                 prompt_budget: int | None = None, harness_resolver=None,
                 before_action_hook=None, prompt_text: str | None = None):
        setup_appworld_root()
        # ``prompt_text`` carries an evolved instruction template straight from a
        # harness candidate, so whole-prompt evolution does not have to round-trip
        # through a file in every worker process.  It must keep the Jinja
        # placeholders (instruction / main_user / app_descriptions).
        self.template = Template((prompt_text or Path(prompt_file).read_text()).lstrip())
        self.max_steps = max_steps
        self.harness_suffix = harness_suffix.strip()
        from msh.context import ContextBudget
        self.prompt_budget = int(os.environ.get("MSH_PROMPT_BUDGET", "32768")) \
            if prompt_budget is None else int(prompt_budget)
        self.context_budget = ContextBudget(self.prompt_budget) if self.prompt_budget else None
        # Optional Harness-Zero-style reviewer: (world, prior_steps, proposed_text) -> text.
        # It runs before execution; only the accepted text enters the trajectory.
        self.reviewer = reviewer
        # Optional post-execution observation hook (deployment middleware).
        self.obs_hook = obs_hook
        # Optional pre-execution validator: (code, visible_history) -> None to
        # allow, or a synthetic observation that replaces the environment output.
        # This is the mechanism-level form of an externalised component: it
        # blocks an action that violates a precondition instead of appending
        # advice after the fact.
        self.before_action_hook = before_action_hook
        # Optional (task_id, instruction) -> (prompt_suffix, obs_hook).  The
        # instruction is only known once the world exists, so state-local
        # components cannot be resolved at construction time.
        self.harness_resolver = harness_resolver

    # ---- context ---------------------------------------------------------
    def initial_messages(self, world) -> list[dict]:
        if self.harness_resolver is not None:
            suffix, hook = self.harness_resolver(world.task.id, world.task.instruction)
            self.harness_suffix = (suffix or "").strip()
            self.obs_hook = hook
        apps = json.dumps([{"name": k, "description": v} for k, v in world.task.app_descriptions.items()], indent=1)
        text = self.template.render(instruction=world.task.instruction, main_user=world.task.supervisor, app_descriptions=apps)
        msgs = text_to_messages(text + "\n\n")
        if self.harness_suffix:
            # Harness rules are visible at deployment; they are part of the
            # initial context, not of any single action's help.
            msgs[-1]["content"] = msgs[-1]["content"].rstrip() + "\n\n[Harness rules]\n" + self.harness_suffix + "\n\n"
        return msgs

    @staticmethod
    def history(initial: list[dict], steps: Sequence[Step], prompt_budget: int | None = None,
                tokenizer=None, return_meta: bool = False):
        """Rebuild chat context after `steps` (help text is never part of it).

        With ``prompt_budget`` set, older assistant/observation pairs are
        dropped from the middle and a visible context note is inserted.  The
        initial system/task messages and the most recent steps are kept.
        """
        msgs = [dict(m) for m in initial]
        for s in steps:
            msgs.append({"role": "assistant", "content": s.assistant + "\n\n"})
            msgs.append({"role": "user", "content": format_output(s.output)})
        if not prompt_budget:
            return (msgs, {}) if return_meta else msgs
        from msh.context import ContextBudget
        fit = ContextBudget(prompt_budget, tokenizer=tokenizer).fit(msgs, len(initial))
        return (fit.messages, fit.meta()) if return_meta else fit.messages

    def fit_history(self, initial: list[dict], steps: Sequence[Step], return_meta: bool = False):
        """Apply the persistent context budget (loads the tokenizer once per process)."""
        msgs = self.history(initial, steps)
        if not self.context_budget:
            return (msgs, {}) if return_meta else msgs
        fit = self.context_budget.fit(msgs, len(initial))
        return (fit.messages, fit.meta()) if return_meta else fit.messages

    # ---- episode ---------------------------------------------------------
    def run_episode(
        self,
        task_id: str,
        policy: Policy | None,
        student_name: str = "",
        prefix: Sequence[Step] = (),
        max_steps: int | None = None,
        seed: int | None = 100,
        keep_outputs: bool = False,
        wall_limit: float | None = None,
    ) -> Trajectory:
        """Replay `prefix` from the reset initial state, then let `policy` continue.

        `prefix` steps are re-executed (not trusted): their outputs are recomputed and
        any mismatch with the recorded output is counted in meta["replay_mismatch"].
        """
        from appworld import AppWorld

        max_steps = max_steps or self.max_steps
        exp = f"msh_scratch/{uuid.uuid4().hex[:12]}"
        traj = Trajectory(task_id=task_id, harness_id=self.harness_id, student=student_name, seed=seed)
        mismatches = []
        with AppWorld(task_id=task_id, experiment_name=exp, random_seed=seed) as world:
            init = self.initial_messages(world)
            traj.meta["n_initial_messages"] = len(init)
            for s in prefix:
                out = world.execute(s.code)
                # Replay must apply the same deployment middleware as the
                # original rollout; otherwise hooked observations are flagged
                # as replay mismatches and valid repairs are discarded.
                if self.obs_hook is not None:
                    out = self.obs_hook(out)
                if s.source != "teacher" and s.output and out != s.output:
                    mismatches.append(s.index)
                traj.steps.append(Step(**{**s.__dict__, "index": len(traj.steps), "output": out}))
                if world.task_completed():
                    break
            t_start = _real_perf()
            while not world.task_completed() and len(traj.steps) < max_steps and policy is not None:
                if wall_limit and _real_perf() - t_start > wall_limit:
                    traj.meta["wall_limit_hit"] = True
                    break
                msgs, ctx_meta = self.fit_history(init, traj.steps, return_meta=True)
                if ctx_meta.get("context_truncated"):
                    traj.meta["context_truncated"] = True
                    traj.meta["context_dropped_pairs"] = ctx_meta["context_dropped_pairs"]
                    traj.meta["context_estimated_tokens"] = ctx_meta["context_estimated_tokens"]
                po = policy(msgs)
                content = po.content
                if self.reviewer is not None:
                    reviewed = self.reviewer(world, traj.steps, content)
                    if reviewed:
                        content = reviewed
                code, text = extract_code(content)
                blocked = None
                if code and self.before_action_hook is not None:
                    visible = "\n".join(f"{s.code}\n{s.output}" for s in traj.steps)
                    blocked = self.before_action_hook(code, visible)
                if blocked is not None:
                    # The action is not executed; the synthetic observation
                    # takes its place.  The step still costs a step on purpose.
                    out = blocked
                    traj.meta["before_action_blocks"] = traj.meta.get("before_action_blocks", 0) + 1
                    traj.meta.setdefault("before_action_steps", []).append(len(traj.steps))
                else:
                    out = world.execute(code) if code else "No code was provided. Write the next step as a ```python code block."
                    if self.obs_hook is not None:
                        out = self.obs_hook(out)
                traj.steps.append(
                    Step(len(traj.steps), text, code, out, po.reasoning, prompt_tokens=po.prompt_tokens, completion_tokens=po.completion_tokens)
                )
            traj.finished = bool(world.task_completed())
            traj.stop_reason = "completed" if traj.finished else ("wall_limit" if traj.meta.get("wall_limit_hit") else ("max_steps" if len(traj.steps) >= max_steps else "no_policy"))
            tracker = world.evaluate()
            traj.success = bool(tracker.success)
            traj.tests = tracker.to_dict(stats_only=True)
        traj.meta["replay_mismatch"] = mismatches
        traj.meta["n_prefix"] = len(prefix)
        # Deployment-hook firing is needed to interpret a 0.0pp acceptance
        # result: a component that never fired cannot have helped or hurt.
        hook = self.obs_hook
        if hook is not None and hasattr(hook, "counts"):
            traj.meta["hook_counts"] = dict(getattr(hook, "counts", {}) or {})
            traj.meta["hook_fired"] = dict(getattr(hook, "fired", {}) or {})
        bh = self.before_action_hook
        if bh is not None and hasattr(bh, "stats"):
            traj.meta["before_action"] = bh.stats()
            traj.meta["before_action_fired"] = dict(getattr(bh, "fired", {}) or {})
        if not keep_outputs:
            shutil.rmtree(DATA_ROOT / "experiments" / "outputs" / exp, ignore_errors=True)
        return traj


def api_policy(chat_model, tag: str, max_tokens: int = 3000) -> Policy:
    """Wrap an msh.llm.ChatModel as a policy."""

    def _p(messages: list[dict]) -> PolicyOutput:
        r = chat_model.chat(messages, tag=tag, max_tokens=max_tokens, stop=["\nOutput:"])
        return PolicyOutput(r.content, r.reasoning, r.prompt_tokens, r.completion_tokens)

    return _p
