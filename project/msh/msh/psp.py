"""PSP-SFT baseline core: task-level privileged instruction, retained in SFT.

PSP (2609.29051) asks an analyzer to read the student's failure and the
reference solution, writes one task-level instruction sigma, reruns the
student with sigma at the start of the task, and trains on successful
trajectories *with sigma retained*. Deployment drops sigma.

This module only implements the core mechanism (no GRPO gate, no on-policy
analyzer loop yet); it is intended as a strong same-teacher-budget baseline.
"""

from __future__ import annotations

from msh.infopolicy import reference_solution
from msh.counterfactual import steps_text

PSP_PROMPT = """An AI agent failed this AppWorld task. Write a short task-level guidance (2-5 sentences) that would help the same agent avoid this failure and complete the task.

Task instruction:
{instruction}

A correct reference solution (privileged; never reveal its concrete values):
```python
{reference}
```

The agent's failed trajectory:
{steps}

Rules: no code, no API names unless they already appear in the trajectory, no concrete values (names, ids, amounts, emails, passwords) that are not already in the trajectory. Give procedural guidance about what to check or in what order to do things. Reply with the guidance text only."""


def make_task_hint(teacher, traj, instruction: str) -> str:
    prompt = PSP_PROMPT.format(
        instruction=instruction,
        reference=reference_solution(traj.task_id),
        steps=steps_text(traj.steps, max_chars=1200),
    )
    r = teacher.chat([{"role": "user", "content": prompt}], tag="psp", max_tokens=4000)
    return (r.content or "").strip()
