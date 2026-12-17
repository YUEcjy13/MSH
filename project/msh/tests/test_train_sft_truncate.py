"""Regression tests for SFT truncation.

AppWorld trajectories are longer than the training context for most samples.
Truncating only the head drops the terminal ``complete_task`` action, so the
model never learns to finish. These tests pin the head+tail policy.
"""

from scripts.train_sft import _truncate_head_tail


def test_short_sequence_is_unchanged():
    ids = list(range(100))
    labels = [-100] * 100
    out_ids, out_labels = _truncate_head_tail(ids, labels, 128)
    assert out_ids == ids
    assert out_labels == labels


def test_long_sequence_keeps_head_and_tail():
    ids = list(range(1000))
    labels = [-100] * 1000
    out_ids, out_labels = _truncate_head_tail(ids, labels, 120)
    assert len(out_ids) == 120
    assert len(out_labels) == 120
    # head is capped at 4096 (here 40) and the rest is the exact tail
    assert out_ids[:40] == list(range(40))
    assert out_ids[40:] == list(range(920, 1000))


def test_truncation_preserves_label_alignment():
    ids = list(range(1000))
    labels = list(range(1000))  # every token labelled, for alignment check
    out_ids, out_labels = _truncate_head_tail(ids, labels, 100)
    assert out_ids == out_labels
