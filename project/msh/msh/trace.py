"""Trajectory schema (v0.3.1 §4, plan_P0 T2).

A trajectory stores everything needed to (a) replay its prefix
deterministically and (b) rebuild the exact chat context the student saw at
every step, so log-probs can be recomputed later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Step:
    index: int
    assistant: str  # full assistant message text as appended to the history
    code: str  # code extracted from `assistant` and executed
    output: str  # environment output for `code`
    reasoning: str = ""  # hidden reasoning (API models), not part of the history
    help_level: int | None = None  # set when this action was produced under help (MSH)
    help_text: str | None = None  # the help shown when generating this action (never kept in history)
    source: str = "student"  # student | teacher | replay
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class Trajectory:
    task_id: str
    harness_id: str
    student: str
    seed: int | None
    steps: list[Step] = field(default_factory=list)
    success: bool | None = None
    tests: dict | None = None  # evaluator report (stats only), never shown to the agent
    finished: bool = False  # agent called complete_task / task marked completed
    stop_reason: str = ""
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Trajectory":
        d = dict(d)
        d["steps"] = [Step(**s) for s in d.get("steps", [])]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        return cls.from_json(json.loads(Path(path).read_text()))
