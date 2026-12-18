"""Student policies.

Two backends share the same ``(policy, meter)`` interface:

* ``api``  — the old DeepSeek-API student, kept for debugging only. Its action
  distribution is not the Qwen distribution, so it cannot be used for kappa.
* ``vllm`` — the local Qwen3-4B-Instruct-2507 served by vLLM's OpenAI-compatible
  endpoint. Sampling and kappa scoring must use this same model and temperature
  (v0.3.1 §4.4, §12.6.5).

Set ``MSH_STUDENT=vllm`` (and optionally ``MSH_VLLM_BASE_URL``,
``MSH_VLLM_MODEL_NAME``, ``MSH_VLLM_MODEL``) before importing/running the
project. Subprocesses inherit these variables.
"""

from __future__ import annotations

import os
import time

from msh.agent import PolicyOutput, api_policy
from msh.config import (
    STUDENT_BACKEND,
    VLLM_API_KEY,
    VLLM_BASE_URL,
    VLLM_MODEL,
    VLLM_MODEL_NAME,
    VLLM_TEMPERATURE,
)
from msh.llm import ChatModel, UsageMeter

API_STUDENT_MODEL = "ep-20260821131632-s66k2"  # deepseek-v4-flash-0731, thinking disabled


def _setting(name: str, default: str) -> str:
    """Read a setting from the shell at call time (so CLI overrides work)."""
    return os.environ.get(name, default)


def _stop_sequences() -> list[str]:
    """Inference stop strings.

    Default stops after the first code block so Qwen does not hallucinate an
    ``Output:`` and thousands of extra tokens. ``MSH_VLLM_STOP`` overrides the
    list for ablations; separate entries with ``||`` and use e.g.
    ``MSH_VLLM_STOP=$'\\nOutput:'`` for the pre-fix behaviour.
    """
    raw = os.environ.get("MSH_VLLM_STOP")
    if raw is None:
        return ["\nOutput:", "```\n"]
    return [s for s in raw.split("||") if s]


class VLLMStudent:
    """Thin OpenAI-compatible client for the local vLLM student server."""

    def __init__(
        self,
        temperature: float | None = None,
        max_tokens: int = 3000,
        timeout: float = 1800.0,
        model_name: str | None = None,
        seed: int | None = None,
    ):
        from openai import OpenAI

        self.base_url = _setting("MSH_VLLM_BASE_URL", VLLM_BASE_URL)
        self.model = model_name or _setting("MSH_VLLM_MODEL_NAME", VLLM_MODEL_NAME)
        self.temperature = VLLM_TEMPERATURE if temperature is None else temperature
        self.max_tokens = int(os.environ.get("MSH_VLLM_MAX_TOKENS", str(max_tokens)))
        # Sampling seed: without it "3 seeds" is three unseeded samples and the
        # paired comparisons carry pure sampling noise.
        env_seed = os.environ.get("MSH_VLLM_SEED")
        self.seed = seed if seed is not None else (int(env_seed) if env_seed else None)
        self.meter = UsageMeter()
        self.client = OpenAI(
            api_key=_setting("MSH_VLLM_API_KEY", VLLM_API_KEY),
            base_url=self.base_url,
            timeout=timeout,
            max_retries=2,
        )

    def __call__(self, messages: list[dict]) -> PolicyOutput:
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=1.0,
            extra_body={"top_k": -1},
            # Qwen often does not emit the API student's "\nOutput:" marker;
            # stop at the end of the first code block instead of generating
            # thousands of extra tokens. extract_code() handles a missing
            # closing fence via PARTIAL_CODE. Override with MSH_VLLM_STOP.
            stop=_stop_sequences(),
            **({"seed": self.seed} if self.seed is not None else {}),
        )
        msg = resp.choices[0].message
        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        self.meter.record(prompt_tokens, completion_tokens, time.time() - t0, tag="student")
        return PolicyOutput(
            content=msg.content or "",
            reasoning=getattr(msg, "reasoning_content", None) or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def vllm_student(temperature: float | None = None, model_name: str | None = None,
                 seed: int | None = None):
    """Return ``(policy, client)`` for the local vLLM student."""
    client = VLLMStudent(temperature=temperature, model_name=model_name, seed=seed)
    return client, client


def api_student(temperature: float | None = None):
    cm = ChatModel(model=API_STUDENT_MODEL, thinking="disabled")
    pol = api_policy(cm, tag="student")
    if temperature is None:
        return pol, cm

    def _p(msgs):
        r = cm.chat(msgs, tag="student", max_tokens=3000, temperature=temperature, stop=["\nOutput:"])
        return PolicyOutput(r.content, r.reasoning, r.prompt_tokens, r.completion_tokens)

    return _p, cm


def student(backend: str | None = None, temperature: float | None = None,
            model_name: str | None = None, seed: int | None = None):
    """Select the student backend (``api`` or ``vllm``).

    The environment variable is read at call time so a parent process can set
    ``MSH_STUDENT`` before spawning counterfactual workers.
    """
    backend = (backend or os.environ.get("MSH_STUDENT", STUDENT_BACKEND) or "api").lower()
    if backend == "api" and model_name:
        raise ValueError(
            "model_name was provided but MSH_STUDENT=api; refusing to silently "
            "ignore the alias and use the API student"
        )
    if backend == "vllm":
        return vllm_student(temperature=temperature, model_name=model_name, seed=seed)
    if backend == "api":
        return api_student(temperature=temperature)
    raise ValueError(f"unknown student backend: {backend!r}")
