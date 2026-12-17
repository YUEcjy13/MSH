import os

from msh.students import _stop_sequences


def test_stop_sequences_default(monkeypatch):
    monkeypatch.delenv("MSH_VLLM_STOP", raising=False)
    assert _stop_sequences() == ["\nOutput:", "```\n"]


def test_stop_sequences_override(monkeypatch):
    monkeypatch.setenv("MSH_VLLM_STOP", "\nOutput:")
    assert _stop_sequences() == ["\nOutput:"]
    monkeypatch.setenv("MSH_VLLM_STOP", "\nOutput:||```\n")
    assert _stop_sequences() == ["\nOutput:", "```\n"]
