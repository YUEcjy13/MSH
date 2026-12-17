"""Cost ledger for MSH runs (four axes: env / teacher / score / train)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _blank() -> dict:
    return {
        "env_steps": 0,
        "rollouts": 0,
        "teacher_calls": 0,
        "teacher_prompt_tokens": 0,
        "teacher_completion_tokens": 0,
        "teacher_reasoning_tokens": 0,
        "teacher_seconds": 0.0,
        "scorer_forwards": 0,
        "scorer_tokens": 0,
        "train_gpu_seconds": 0.0,
        "wall_seconds": 0.0,
    }


def _add_into(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


@dataclass
class CostLedger:
    """Accumulates costs by arm/tag without depending on a particular backend."""

    total: dict = field(default_factory=_blank)
    by_arm: dict[str, dict] = field(default_factory=dict)
    by_tag: dict[str, dict] = field(default_factory=dict)
    limits: dict = field(default_factory=dict)

    def add(self, arm: str = "default", tag: str = "default", **costs) -> None:
        for key, value in costs.items():
            if key not in self.total:
                raise KeyError(f"unknown cost axis: {key}")
            self.total[key] += value
        self.total["teacher_calls"] = self.total.get("teacher_calls", 0)
        for bucket, name in ((self.by_arm, arm), (self.by_tag, tag)):
            row = bucket.setdefault(name, _blank())
            for key, value in costs.items():
                row[key] += value

    def add_teacher_usage(self, usage: dict, arm: str = "default", tag: str = "teacher") -> None:
        self.add(
            arm=arm,
            tag=tag,
            teacher_calls=int(usage.get("calls", 0)),
            teacher_prompt_tokens=int(usage.get("prompt_tokens", 0)),
            teacher_completion_tokens=int(usage.get("completion_tokens", 0)),
            teacher_reasoning_tokens=int(usage.get("reasoning_tokens", 0)),
            teacher_seconds=float(usage.get("seconds", 0.0)),
        )

    def add_scorer(self, forward: int = 1, tokens: int = 0, arm: str = "default", tag: str = "score") -> None:
        self.add(arm=arm, tag=tag, scorer_forwards=forward, scorer_tokens=tokens)

    def add_train(self, gpu_seconds: float, arm: str = "default", tag: str = "train") -> None:
        self.add(arm=arm, tag=tag, train_gpu_seconds=float(gpu_seconds))

    def add_env(self, steps: int = 0, rollouts: int = 0, arm: str = "default", tag: str = "env") -> None:
        self.add(arm=arm, tag=tag, env_steps=int(steps), rollouts=int(rollouts))

    def exceeded(self) -> dict[str, float]:
        out = {}
        for key, limit in self.limits.items():
            value = self.total.get(key, 0)
            if limit is not None and value > limit:
                out[key] = value - limit
        return out

    def merge(self, other: "CostLedger") -> None:
        _add_into(self.total, other.total)
        for bucket_name in ("by_arm", "by_tag"):
            dst = getattr(self, bucket_name)
            for name, row in getattr(other, bucket_name).items():
                _add_into(dst.setdefault(name, _blank()), row)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CostLedger":
        return cls(
            total={**_blank(), **d.get("total", {})},
            by_arm=d.get("by_arm", {}),
            by_tag=d.get("by_tag", {}),
            limits=d.get("limits", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "CostLedger":
        return cls.from_dict(json.loads(Path(path).read_text()))
