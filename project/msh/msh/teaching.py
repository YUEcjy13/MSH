"""Versioned teaching harness (v0.3.1 §6.5, P4 skeleton).

A version is a set of prompt templates plus search parameters. The executor,
leakage audit and statistics stay fixed; only the prompts are evolvable. This
module deliberately stores raw text so a GEPA-style proposer can edit one
template at a time and the evaluator can compare the old/new version on the
same dev_val failure set.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from msh.ladder import L1_TEXT, L2_PROMPT, L3_PROMPT, LOCATOR_PROMPT, TeachingHarness


@dataclass
class TeachingVersion:
    version: int = 0
    locator_prompt: str = LOCATOR_PROMPT
    l1_text: str = L1_TEXT
    l2_prompt: str = L2_PROMPT
    l3_prompt: str = L3_PROMPT
    K: int = 3
    meta: dict = field(default_factory=dict)

    def harness(self, teacher, max_out_chars: int = 1200, help_teacher=None) -> TeachingHarness:
        return TeachingHarness(
            teacher, K=self.K, max_out_chars=max_out_chars,
            locator_prompt=self.locator_prompt, l1_text=self.l1_text,
            l2_prompt=self.l2_prompt, l3_prompt=self.l3_prompt,
            help_teacher=help_teacher,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str) -> "TeachingVersion":
        d = json.loads(Path(path).read_text())
        return cls(**d)
