"""Repair distance (kappa), v0.3.1 §4.4.

kappa_l(s) = KL(pi_acc_l(.|s) || pi_theta(.|s))
           = E_{a ~ pi_acc_l}[log pi_l(a|s) - log pi_theta(a|s)]  (dependence)
             + log 1 / p_acc_l(s)                                  (rarity)

Estimator from m sampled actions at level l, of which the set A_l repairs:

kappa_hat = mean_{a in A_l}[log pi_l(a|s) - log pi_theta(a|s)] + log(m / |A_l|)

Log-probabilities of an action are computed by teacher-forcing the student
(an open-weight HF model) on the chat context, with and without the help text.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

from msh.config import (
    VLLM_API_KEY,
    VLLM_BASE_URL,
    VLLM_MAX_MODEL_LEN,
    VLLM_MODEL,
    VLLM_MODEL_NAME,
)


@dataclass
class KappaEstimate:
    level: int
    kappa: float  # nats, sequence level
    dependence: float
    rarity: float
    n_sampled: int
    n_accepted: int
    mean_tokens: float

    @property
    def kappa_per_token(self) -> float:
        return self.kappa / max(self.mean_tokens, 1.0)


def kappa_hat(
    level: int,
    logp_with_help: Sequence[float],
    logp_without_help: Sequence[float],
    n_sampled: int,
    n_tokens: Sequence[int] | None = None,
) -> KappaEstimate | None:
    """Estimate kappa from the accepted actions only.

    logp_with_help[i] / logp_without_help[i] are sequence log-probs of the i-th
    accepted action. For level 0 (no help) both lists are identical, so the
    dependence term is exactly zero. For level 4 (teacher action) pass the
    student log-prob of the teacher action as `logp_without_help` and 0.0 as
    `logp_with_help` (a deterministic teacher), which gives kappa = -log pi_theta(a).
    Returns None when nothing was accepted (level cannot repair this state).
    """
    k = len(logp_with_help)
    if k != len(logp_without_help):
        raise ValueError("log-prob lists must align")
    if k == 0:
        return None
    if n_sampled < k:
        raise ValueError("n_sampled must be >= number of accepted actions")
    dep = sum(a - b for a, b in zip(logp_with_help, logp_without_help)) / k
    rar = math.log(n_sampled / k)
    toks = (sum(n_tokens) / k) if n_tokens else 1.0
    return KappaEstimate(level, dep + rar, dep, rar, n_sampled, k, toks)


def exact_kappa(pi_level: Sequence[float], pi_student: Sequence[float], accept: Sequence[bool]) -> tuple[float, float, float]:
    """Exact KL and its decomposition on a finite action set (used in tests)."""
    p_acc = sum(p for p, ok in zip(pi_level, accept) if ok)
    if p_acc == 0:
        raise ValueError("no repairing action has positive mass")
    kl = 0.0
    dep = 0.0
    for p_l, p_s, ok in zip(pi_level, pi_student, accept):
        if not ok or p_l == 0:
            continue
        q = p_l / p_acc
        kl += q * math.log(q / p_s)
        dep += q * (math.log(p_l) - math.log(p_s))
    return kl, dep, math.log(1 / p_acc)


class ActionScorer:
    """Teacher-forced log-prob of an assistant action under a local HF student."""

    def __init__(self, model_path: str, device: str = "cpu", dtype: str = "float32", max_context_tokens: int | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=getattr(torch, dtype), local_files_only=True
        )
        self.model.to(device).eval()
        self.device = device
        # CPU only (P0): full AppWorld contexts reach 30k+ tokens and the attention of a
        # single forward pass does not fit in 15 GB. When set, the middle of the prefix is
        # dropped (head = instructions, tail = recent steps). On GPU leave this None.
        self.max_context_tokens = max_context_tokens
        self.truncated_calls = 0

    def _prefix_ids(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def logprob(self, messages: list[dict], action: str) -> tuple[float, int]:
        """Sum of log p(action tokens | chat prefix); returns (logprob, n_tokens)."""
        torch = self.torch
        prefix = self._prefix_ids(messages)
        act = self.tok(action, add_special_tokens=False)["input_ids"]
        if self.max_context_tokens and len(prefix) + len(act) > self.max_context_tokens:
            budget = max(self.max_context_tokens - len(act), 1024)
            head = budget // 2
            prefix = prefix[:head] + prefix[-(budget - head):]
            self.truncated_calls += 1
        ids = torch.tensor([prefix + act], device=self.device)
        # Only the action positions need logits: computing the full [T, vocab] matrix for
        # a 30k-token AppWorld context would need tens of GB.
        keep = len(act) + 1
        with torch.no_grad():
            logits = self.model(ids, logits_to_keep=keep).logits[0, :-1].float()  # predicts the action tokens
        logp = torch.log_softmax(logits, dim=-1)
        targets = ids[0, -len(act):]
        token_lp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        return float(token_lp.sum()), len(act)


def _vllm_setting(name: str, default: str) -> str:
    """Read a vLLM setting at call time, so CLI/environment overrides work."""
    return os.environ.get(name, default)


def _logprob_from_entry(entry, token_id: int):
    """Extract the log-probability of ``token_id`` from one prompt_logprobs entry."""
    if entry is None:
        return None
    if isinstance(entry, (int, float)):
        return float(entry)
    if isinstance(entry, dict):
        # vLLM's JSON shape: {"<token_id>": {"logprob": -1.23, ...}, ...}
        for key in (str(token_id), token_id):
            if key in entry:
                value = entry[key]
                if isinstance(value, dict):
                    if "logprob" in value:
                        return float(value["logprob"])
                    return None
                return float(value)
        if "logprob" in entry:
            return float(entry["logprob"])
        return None
    if isinstance(entry, list):
        for item in entry:
            if isinstance(item, dict) and int(item.get("token_id", -1)) == token_id:
                return float(item["logprob"])
    return None


class VLLMScorer:
    """Action log-probability from a running vLLM OpenAI-compatible server.

    The prompt is sent as token ids (prefix chat template + action tokens), so
    tokenization is exact and the boundary between prefix and action cannot be
    altered by a re-tokenization of the concatenated string. ``prompt_logprobs``
    returns the raw (temperature-1) log-probability of every prompt token; we sum
    the action positions.

    This is the scorer that must be used together with ``MSH_STUDENT=vllm``:
    same model, same tokenizer, full context, temperature 1.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        tokenizer_path: str | None = None,
        max_model_len: int | None = None,
        timeout: float = 1800.0,
    ):
        import httpx
        from transformers import AutoTokenizer

        self.base_url = _vllm_setting("MSH_VLLM_BASE_URL", VLLM_BASE_URL).rstrip("/")
        self.model_name = model_name or _vllm_setting("MSH_VLLM_MODEL_NAME", VLLM_MODEL_NAME)
        tok_path = tokenizer_path or _vllm_setting("MSH_VLLM_MODEL", VLLM_MODEL)
        self.tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
        self.max_model_len = max_model_len or int(
            _vllm_setting("MSH_VLLM_MAX_MODEL_LEN", str(VLLM_MAX_MODEL_LEN))
        )
        self.client = httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {_vllm_setting('MSH_VLLM_API_KEY', VLLM_API_KEY)}"},
        )

    def _prefix_ids(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _request(self, ids: list[int], prompt_logprobs: bool):
        payload = {
            "model": self.model_name,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "add_special_tokens": False,
        }
        if prompt_logprobs:
            payload["prompt_logprobs"] = 0
        else:
            payload["echo"] = True
            payload["logprobs"] = 0
        resp = self.client.post(f"{self.base_url}/completions", json=payload)
        resp.raise_for_status()
        return resp.json()

    def logprob(self, messages: list[dict], action: str) -> tuple[float, int]:
        """Sum of log p(action tokens | chat prefix); returns (logprob, n_tokens)."""
        prefix = self._prefix_ids(messages)
        act = self.tok(action, add_special_tokens=False)["input_ids"]
        if not act:
            return 0.0, 0
        full = prefix + act
        if len(full) > self.max_model_len:
            raise ValueError(
                f"context length {len(full)} exceeds MSH_VLLM_MAX_MODEL_LEN={self.max_model_len}; "
                "do not truncate for kappa"
            )
        data = self._request(full, prompt_logprobs=True)
        plps = data.get("prompt_logprobs")
        if plps:
            vals = []
            for offset, token_id in enumerate(act):
                entry = plps[len(prefix) + offset]
                lp = _logprob_from_entry(entry, token_id)
                if lp is None:
                    raise ValueError(
                        f"vLLM prompt_logprobs missing token {token_id} at position "
                        f"{len(prefix) + offset}"
                    )
                vals.append(lp)
            return float(sum(vals)), len(act)

        # Fallback for servers that expose only the OpenAI echo/logprobs shape.
        data = self._request(full, prompt_logprobs=False)
        logprobs = (data.get("choices") or [{}])[0].get("logprobs") or {}
        token_lps = logprobs.get("token_logprobs")
        if token_lps is None:
            raise RuntimeError("vLLM response has neither prompt_logprobs nor token_logprobs")
        vals = token_lps[-len(act):]
        if any(v is None for v in vals):
            raise RuntimeError("vLLM echo/logprobs returned a null action logprob")
        return float(sum(vals)), len(act)

    def close(self) -> None:
        self.client.close()
