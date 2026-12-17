"""Harness-Zero-style reviewer baseline (core mechanism).

The student proposes an action under H0; the reviewer reads the task, the
privileged reference solution, the prefix and the proposal, then either PASSes
it or REPLACEs it with a complete action in the student's format. Only the
accepted action enters the student-visible trajectory, so deployment needs no
reviewer.

This is a core-mechanism reproduction (one teacher call per step), not a
reimplementation of the paper's full Harness-Zero pipeline.
"""

from __future__ import annotations

import json
import re

from msh.counterfactual import steps_text
from msh.infopolicy import reference_solution

REVIEW_PROMPT = """You are reviewing one action of an AI agent solving an AppWorld task.

Task instruction:
{instruction}

A correct reference solution (privileged; never reveal its concrete values):
```python
{reference}
```

The agent's steps so far:
{steps}

The agent now proposes this action:
```text
{proposal}
```

Decide whether the proposal should be executed unchanged (PASS) or replaced (REPLACE). If it is wrong, unsafe, or likely to derail the task, write a complete replacement action in the same format: a short thought followed by exactly ONE ```python code block, using only information available to the agent so far (earlier outputs, docs, instruction); do not hardcode values the agent has not observed.

Answer with JSON only:
{{"decision": "PASS" or "REPLACE", "replacement": "<full action text; empty for PASS>"}}"""


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("no JSON in reviewer reply")
    return json.loads(m.group(0))


class Reviewer:
    def __init__(self, teacher, max_out_chars: int = 1200):
        self.teacher = teacher
        self.max_out_chars = max_out_chars
        self.log: list[dict] = []

    def __call__(self, world, steps, proposed: str) -> str:
        try:
            ref = reference_solution(world.task_id)
        except PermissionError:
            return proposed
        prompt = REVIEW_PROMPT.format(
            instruction=world.task.instruction,
            reference=ref,
            steps=steps_text(steps, self.max_out_chars),
            proposal=proposed[:8000],
        )
        try:
            r = self.teacher.chat([{"role": "user", "content": prompt}], tag="reviewer", max_tokens=6000)
            data = _parse(r.content)
        except Exception as e:
            self.log.append({"step": len(steps), "decision": "PASS", "error": repr(e)[:200]})
            return proposed
        decision = str(data.get("decision", "PASS")).upper()
        repl = (data.get("replacement") or "").strip()
        self.log.append({"step": len(steps), "decision": decision, "replacement_chars": len(repl)})
        if decision == "REPLACE" and repl and "```python" in repl:
            return repl
        return proposed
