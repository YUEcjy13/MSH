"""Context-window policy for student prompts.

AppWorld episodes can accumulate hundreds of thousands of tokens of
observations.  The Qwen3 model has a 40,960-token window, so a naive history
eventually gets rejected by vLLM.  The full framework uses one uniform policy:

* keep the initial system/task messages;
* keep the most recent assistant/observation pairs;
* insert one visible context note when older pairs are dropped;
* aim for a 32k prompt budget, leaving 8k for generation.

The policy is applied to every arm (H0 and H_t) and to repair prefix replay.
Truncation is recorded in trajectory metadata, never silently ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

NOTE = ("[Context note] Earlier steps were omitted to fit the context window. "
        "Continue from the most recent steps; re-query anything you still need.")


@dataclass
class ContextFit:
    messages: list[dict]
    dropped_pairs: int = 0
    estimated_tokens: int = 0
    budget: int = 0
    truncated: bool = False

    def meta(self) -> dict:
        return {
            "context_truncated": self.truncated,
            "context_dropped_pairs": self.dropped_pairs,
            "context_estimated_tokens": self.estimated_tokens,
            "context_budget": self.budget,
        }


class ContextBudget:
    """Fit a chat history into a token budget without breaking message roles."""

    def __init__(self, prompt_budget: int | None = None, tokenizer=None,
                 chars_per_token: float = 1.5):
        self.prompt_budget = int(os.environ.get("MSH_PROMPT_BUDGET", "32768")) \
            if prompt_budget is None else int(prompt_budget)
        self.tokenizer = tokenizer
        self.chars_per_token = chars_per_token

    def _text(self, messages: list[dict]) -> str:
        return "\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in messages)

    def count(self, messages: list[dict]) -> int:
        text = self._text(messages)
        # Cheap upper-bound guard: never load the tokenizer for small prompts.
        if len(text) <= self.prompt_budget * self.chars_per_token:
            return int(len(text) / self.chars_per_token) + 1
        if self.tokenizer is None:
            # Do not import transformers inside the AppWorld worker: doing so
            # makes freezegun scan partially-initialized transformers modules
            # and raise NameError("torch") on some long tasks.  A 1.5 chars/token
            # estimate is conservative (over-truncates), which is safe here.
            return int(len(text) / self.chars_per_token) + 1
        try:
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            # transformers returns a BatchEncoding (dict-like), not a bare list.
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return len(ids)
        except Exception:
            try:
                return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            except Exception:
                return int(len(text) / self.chars_per_token) + 1

    def fit(self, messages: list[dict], initial_n: int) -> ContextFit:
        full = self.count(messages)
        if full <= self.prompt_budget:
            return ContextFit(list(messages), 0, full, self.prompt_budget, False)
        initial = list(messages[:initial_n])
        body = list(messages[initial_n:])
        # body is a sequence of assistant/user pairs; keep whole pairs only.
        pairs = [body[i:i + 2] for i in range(0, len(body), 2)]
        best = initial
        best_count = self.count(initial)
        dropped = len(pairs)
        for keep in range(len(pairs), -1, -1):
            # Append the note to the last initial user message instead of
            # creating two consecutive user turns.
            candidate = [dict(m) for m in initial]
            if keep < len(pairs):
                if candidate and candidate[-1].get("role") == "user":
                    candidate[-1]["content"] = (candidate[-1].get("content", "").rstrip()
                                                + "\n\n" + NOTE)
                else:
                    candidate.append({"role": "user", "content": NOTE})
            for p in pairs[len(pairs) - keep:]:
                candidate.extend(p)
            c = self.count(candidate)
            if c <= self.prompt_budget:
                best, best_count, dropped = candidate, c, len(pairs) - keep
                break
        return ContextFit(best, dropped, best_count, self.prompt_budget, dropped > 0)
