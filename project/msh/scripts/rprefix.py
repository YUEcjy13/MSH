"""R-Prefix: the opening of the reference solution, used as a training scaffold.

Work order 2027-01-07 (R-1).  Two rules the order insists on:

  * the prefix is the first ``frac`` of the reference solution, cut on a sentence
    boundary, with every ``\\boxed{...}`` and any trailing answer expression
    stripped -- the scaffold may shape the approach but must not hand over the
    answer;
  * injection is **unconditional**: every trajectory independently gets the
    prefix with probability p (balanced mode: index parity), never conditioned
    on whether that trajectory errored.  Conditioning on the error would make
    the hint group "all trajectories that erred" and the clean group a mixture,
    so the two arms would differ on outcome itself and the stratified baseline
    would absorb the error signal -- the experiment would manufacture its own
    conclusion.
"""
from __future__ import annotations

import re

_BOXED = re.compile(r"\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}")
_ANSWER_TAIL = re.compile(r"(?i)(the\s+)?(final\s+|answer\s*(is|:))[^.]*\.?\s*$")
_SENT_END = re.compile(r"[.!?。！？]\s")


def strip_answer(text):
    out = _BOXED.sub("", text)
    out = _ANSWER_TAIL.sub("", out)
    return out.strip()


def build_prefix(solution, frac=0.27, min_chars=80):
    """First ``frac`` of the solution, cut at a sentence boundary, answers removed."""
    s = strip_answer(str(solution or ""))
    if len(s) <= min_chars:
        return s
    cut = int(len(s) * frac)
    tail = s[cut:]
    m = _SENT_END.search(tail)
    end = cut + (m.end() if m else 0)
    prefix = s[:end].strip()
    return prefix if len(prefix) >= min_chars else s[:max(min_chars, cut)].strip()


def hint_for(task, index_in_group, prob=0.5, frac=0.27, balanced=True):
    """Return (prefix or None, injected: bool).

    balanced: even indices inside the group get it, odd do not -> exactly half,
    zero allocation variance.  Otherwise an independent Bernoulli(prob).
    """
    import random
    if balanced:
        take = (index_in_group % 2 == 0)
    else:
        take = random.random() < prob
    if not take:
        return None, False
    return build_prefix(task.get("solution", ""), frac=frac), True


def apply_prefix_to_question(question, prefix):
    if not prefix:
        return question
    return (f"{question}\n\n[参考思路的开头，仅供组织思路；答案必须自行推导]\n{prefix}\n")


def leaks_answer(prefix, gold):
    """Sanity: the prefix itself must not contain the final answer."""
    if not prefix:
        return False
    g = str(gold or "").strip()
    if not g:
        return False
    if g in prefix:
        return True
    return bool(_BOXED.search(prefix) and g in _BOXED.search(prefix).group(0))
