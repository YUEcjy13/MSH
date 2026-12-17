"""Chat client for the teacher model (and API-based student during P0).

The teacher is DeepSeek-V4.1-Flash served through Volcano Ark's
OpenAI-compatible endpoint, with thinking enabled and a configurable
reasoning effort.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import httpx
from openai import OpenAI

from msh.config import EXTERNAL_PROXY, load_env

# AppWorld freezes time.time() via freezegun inside episodes; keep the real clock.
_real_time = time.time


@dataclass
class ChatResult:
    content: str
    reasoning: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    seconds: float


@dataclass
class UsageMeter:
    """Accumulates token usage so every run can report its teacher cost."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    seconds: float = 0.0
    by_tag: dict = field(default_factory=dict)

    def record(self, prompt_tokens: int, completion_tokens: int, seconds: float = 0.0,
               reasoning_tokens: int = 0, tag: str = "default") -> None:
        """Record one call (used by non-ChatModel backends such as vLLM)."""
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.reasoning_tokens += reasoning_tokens
        self.seconds += seconds
        t = self.by_tag.setdefault(tag, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        t["calls"] += 1
        t["prompt_tokens"] += prompt_tokens
        t["completion_tokens"] += completion_tokens

    def add(self, r: ChatResult, tag: str) -> None:
        self.record(r.prompt_tokens, r.completion_tokens, r.seconds, r.reasoning_tokens, tag)

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "seconds": round(self.seconds, 2),
            "by_tag": self.by_tag,
        }


class ChatModel:
    def __init__(
        self,
        model: str | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
        max_retries: int = int(os.environ.get("TEACHER_MAX_RETRIES", "8")),
        timeout: float = float(os.environ.get("TEACHER_TIMEOUT", "300")),
    ):
        load_env()
        self.model = model or os.environ["TEACHER_MODEL"]
        self.thinking = thinking or os.environ.get("TEACHER_THINKING", "enabled")
        self.reasoning_effort = reasoning_effort or os.environ.get("TEACHER_REASONING_EFFORT", "low")
        self.max_retries = max_retries
        self.client = OpenAI(
            api_key=os.environ["ARK_API_KEY"],
            base_url=os.environ["ARK_BASE_URL"],
            http_client=httpx.Client(proxy=EXTERNAL_PROXY, timeout=timeout),
            max_retries=0,
        )
        self.meter = UsageMeter()

    def chat(
        self,
        messages: list[dict],
        tag: str = "default",
        max_tokens: int = 4096,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> ChatResult:
        extra = {"thinking": {"type": self.thinking}}
        if self.thinking == "enabled" and self.reasoning_effort:
            extra["reasoning_effort"] = self.reasoning_effort
        kwargs = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "extra_body": extra}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stop:
            kwargs["stop"] = stop
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = _real_time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as e:  # network / rate limit; retry with backoff
                last_err = e
                # 429 is an account-level concurrency limit, not a transient
                # single-request error.  Give the shared account time to drain
                # instead of burning the retry budget in ~20 seconds.
                base = float(os.environ.get("TEACHER_BACKOFF", "5"))
                time.sleep(min(60.0, base * (2 ** attempt)))
                continue
            msg = resp.choices[0].message
            usage = resp.usage
            details = getattr(usage, "completion_tokens_details", None)
            result = ChatResult(
                content=msg.content or "",
                reasoning=getattr(msg, "reasoning_content", None) or "",
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
                seconds=_real_time() - t0,
            )
            self.meter.add(result, tag)
            return result
        raise RuntimeError(f"chat failed after {self.max_retries} attempts: {last_err}")
