"""Parsing of vLLM prompt_logprobs entries (no server)."""

from msh.kappa import _logprob_from_entry


def test_dict_keyed_by_token_id():
    assert _logprob_from_entry({"123": {"logprob": -1.5, "rank": 1}}, 123) == -1.5


def test_dict_with_token_id_key():
    assert _logprob_from_entry({123: -2.0}, 123) == -2.0


def test_list_shape():
    entry = [{"token_id": 123, "logprob": -0.25}, {"token_id": 456, "logprob": -3.0}]
    assert _logprob_from_entry(entry, 123) == -0.25
    assert _logprob_from_entry(entry, 456) == -3.0


def test_missing_returns_none():
    assert _logprob_from_entry(None, 1) is None
    assert _logprob_from_entry({"2": {"logprob": -1.0}}, 1) is None
