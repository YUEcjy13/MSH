"""Live vLLM student/scorer smoke tests.

Skipped by default. Run inside a Slurm job after the server is healthy:

  MSH_VLLM_TEST=1 MSH_STUDENT=vllm \
  MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1 \
  MSH_VLLM_MODEL_NAME=qwen3-4b-msh \
  python -m pytest -q tests/test_vllm_scorer.py
"""

import math
import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("MSH_VLLM_TEST"), reason="needs a live vLLM server")


def test_vllm_student_generates():
    from msh.students import vllm_student

    pol, cm = vllm_student(temperature=1.0)
    out = pol([{"role": "user", "content": "Write one line of Python that prints hello."}])
    assert out.content.strip()
    assert cm.meter.calls == 1


def test_vllm_scorer_returns_finite_logprob():
    from msh.kappa import VLLMScorer

    sc = VLLMScorer()
    msgs = [{"role": "user", "content": "Write one line of Python that prints hello."}]
    lp, n = sc.logprob(msgs, "print('hello')")
    sc.close()
    assert n > 0
    assert math.isfinite(lp)
    assert lp < 0
