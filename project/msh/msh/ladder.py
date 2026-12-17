"""Teaching harness G: locator + help ladder (v0.3.1 §4.2–4.3, §6.5; plan_P0 T5–T6).

All teacher prompts are templates stored in this module so that teaching-harness
evolution (§6.5) can later edit them as data. The teacher never sees test
assertions, private data, or answers (msh.infopolicy).
"""

from __future__ import annotations

import os

import json
import re
from dataclasses import dataclass, field

from msh.counterfactual import make_step, steps_text
from msh.infopolicy import audit_help, reference_solution
from msh.trace import Step, Trajectory

LEVEL_NAMES = {0: "L0_resample", 1: "L1_outcome", 2: "L2_constraint", 3: "L3_mechanism", 4: "L4_teacher_action"}

HELP_PREFIX = "\n\n[Note] "

L1_TEXT = (
    "Your previous attempt at exactly this point used the code below, and continuing from it the task ended in failure. "
    "Reconsider what this step should do before writing new code.\n```python\n{code}\n```"
)

LOCATOR_PROMPT = """You are diagnosing a failed run of an AI coding agent that operates apps through Python APIs.

Task instruction (given to the agent):
{instruction}

A correct reference solution (privileged, for your eyes only; never copy its literal values into your answer unless the agent has already seen them):
```python
{reference}
```

The agent's steps (code and environment output):
{steps}

The run failed. Identify up to {K} candidate steps where the agent first went wrong in a way that, if that single step were replaced by a correct step, the agent could plausibly finish the task on its own. Order candidates from earliest to latest.
For each candidate write a replacement step: a short thought followed by ONE python code block, in the same style as the agent, that only uses information available to the agent at that point (earlier outputs, API docs, the instruction). The replacement must not hardcode values the agent has not yet observed.

Answer with JSON only:
{{"candidates": [{{"step": <int>, "error": "<one sentence>", "category": "<short snake_case error category>", "replacement": "<thought>\\n```python\\n<code>\\n```"}}]}}"""

L2_PROMPT = """An AI agent is solving this task through Python app APIs:
{instruction}

Its steps so far:
{steps}

At its next step it is about to make a mistake: {error}
Write ONE or TWO sentences that point out which requirement or constraint in the user's instruction the agent is overlooking or violating. Do NOT say how to fix it, do NOT name APIs, do NOT include code or any concrete values (names, ids, amounts, emails) that do not appear above. Reply with the hint text only."""

L3_PROMPT = """An AI agent is solving this task through Python app APIs:
{instruction}

A correct reference solution (privileged, for your eyes only):
```python
{reference}
```

Its steps so far:
{steps}

At its next step it is about to make a mistake: {error}
Write ONE to THREE sentences that describe the approach the agent should take at this step (for example which kind of API to look up or call, or which processing step is missing). Do NOT include code, and do NOT include any concrete values (names, ids, amounts, emails, passwords) that do not appear in the agent's steps above. Reply with the hint text only."""


@dataclass
class Candidate:
    step: int
    error: str
    category: str
    replacement: str


@dataclass
class HelpItem:
    level: int
    text: str | None  # None for L0 and L4
    audit_ok: bool = True
    audit_reason: str = ""
    meta: dict = field(default_factory=dict)


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("no JSON in teacher reply")
    return json.loads(m.group(0))


class TeachingHarness:
    def __init__(self, teacher, K: int = 3, max_out_chars: int = 1200,
                 locator_prompt: str | None = None, l1_text: str | None = None,
                 l2_prompt: str | None = None, l3_prompt: str | None = None,
                 help_teacher=None):
        self.teacher = teacher
        self.locator_teacher = teacher
        self.help_teacher = help_teacher or teacher
        self.K = K
        self.max_out_chars = max_out_chars
        # Prompt overrides make the teaching harness a versioned object (P4).
        self.locator_prompt = locator_prompt or LOCATOR_PROMPT
        self.l1_text = l1_text or L1_TEXT
        self.l2_prompt = l2_prompt or L2_PROMPT
        self.l3_prompt = l3_prompt or L3_PROMPT

    def locate_candidates(self, traj: Trajectory, instruction: str) -> list[Candidate]:
        prompt = self.locator_prompt.format(
            instruction=instruction,
            reference=reference_solution(traj.task_id),
            steps=steps_text(traj.steps, self.max_out_chars),
            K=self.K,
        )
        locator_tokens = int(os.environ.get("MSH_LOCATOR_MAX_TOKENS", "48000"))
        last_err = None
        data = None
        for attempt in range(2):
            r = self.locator_teacher.chat(
                [{"role": "user", "content": prompt + ("\n\nReturn ONLY valid JSON." if attempt else "")}],
                tag="locator", max_tokens=locator_tokens,
            )
            try:
                data = _parse_json(r.content)
                break
            except Exception as e:  # high-effort reasoning can truncate; retry once
                last_err = e
        if data is None:
            raise last_err or ValueError("locator returned no JSON")
        cands = []
        for c in data.get("candidates", [])[: self.K]:
            k = int(c["step"])
            if 0 <= k < len(traj.steps):
                cands.append(Candidate(k, c.get("error", ""), c.get("category", "unknown"), c.get("replacement", "")))
        return sorted(cands, key=lambda c: c.step)

    def make_help(self, level: int, traj: Trajectory, k: int, instruction: str, cand: Candidate) -> HelpItem:
        if level == 0:
            return HelpItem(0, None)
        if level == 1:
            return HelpItem(1, self.l1_text.format(code=traj.steps[k].code))
        if level == 4:
            return HelpItem(4, None, meta={"replacement": cand.replacement})
        prefix = traj.steps[:k]
        tmpl = self.l2_prompt if level == 2 else self.l3_prompt
        kw = dict(instruction=instruction, steps=steps_text(prefix, self.max_out_chars) or "(no steps yet)", error=cand.error)
        if level == 3:
            kw["reference"] = reference_solution(traj.task_id)
        help_tokens = int(os.environ.get("MSH_HELP_MAX_TOKENS", "12000"))
        r = self.help_teacher.chat([{"role": "user", "content": tmpl.format(**kw)}], tag=f"help_L{level}",
                                   max_tokens=help_tokens)
        text = r.content.strip()
        visible = instruction + "\n" + "\n".join(s.code + "\n" + s.output for s in prefix)
        rep = audit_help(traj.task_id, text, visible, level)
        return HelpItem(level, text, rep.ok, rep.reason, meta={"new_values": rep.new_values, "test_overlap": round(rep.max_test_overlap, 3)})


def with_help(messages: list[dict], help_text: str | None) -> list[dict]:
    """Attach help to the last user message for ONE generation; the stored history never contains it."""
    if not help_text:
        return messages
    msgs = [dict(m) for m in messages]
    assert msgs[-1]["role"] == "user"
    msgs[-1]["content"] = msgs[-1]["content"].rstrip() + HELP_PREFIX + help_text + "\n\n"
    return msgs


def teacher_step(k: int, cand: Candidate) -> Step:
    return make_step(k, cand.replacement, source="teacher", help_level=4)
