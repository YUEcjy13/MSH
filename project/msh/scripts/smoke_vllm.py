"""Minimal smoke test for the local vLLM student + scorer (G0).

Run this inside a Slurm job after the vLLM server is healthy:

  MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1 \
  MSH_VLLM_MODEL_NAME=qwen3-4b-msh \
  python -m scripts.smoke_vllm

It checks (1) chat generation, (2) /v1/completions prompt_logprobs parsing,
and (3) that sampling and scoring use the same model name. It does not touch
AppWorld.
"""

from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("MSH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model-name", default=os.environ.get("MSH_VLLM_MODEL_NAME", "qwen3-4b-msh"))
    ap.add_argument("--model-path", default=os.environ.get("MSH_VLLM_MODEL", ""))
    ap.add_argument("--max-model-len", type=int, default=int(os.environ.get("MSH_VLLM_MAX_MODEL_LEN", "40960")))
    a = ap.parse_args()

    os.environ["MSH_VLLM_BASE_URL"] = a.base_url
    os.environ["MSH_VLLM_MODEL_NAME"] = a.model_name
    if a.model_path:
        os.environ["MSH_VLLM_MODEL"] = a.model_path

    from openai import OpenAI

    client = OpenAI(api_key="EMPTY", base_url=a.base_url, timeout=600)
    messages = [{"role": "user", "content": "Write one line of Python that prints hello."}]
    r = client.chat.completions.create(
        model=a.model_name, messages=messages, max_tokens=64, temperature=1.0,
        top_p=1.0, extra_body={"top_k": -1}, stop=["\nOutput:", "```\n"],
    )
    content = r.choices[0].message.content or ""

    from msh.kappa import VLLMScorer

    scorer = VLLMScorer(
        base_url=a.base_url, model_name=a.model_name,
        tokenizer_path=a.model_path or None, max_model_len=a.max_model_len,
    )
    action = "print('hello')"
    lp, ntok = scorer.logprob(messages, action)
    scorer.close()

    print(json.dumps({
        "base_url": a.base_url,
        "model_name": a.model_name,
        "generation": content.strip()[:200],
        "scored_action": action,
        "logprob": lp,
        "n_tokens": ntok,
        "finite": lp == lp and abs(lp) != float("inf"),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
