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


REDACTION = "▢"


def redact_answer(prefix, gold):
    """Replace occurrences of the gold value inside the prefix with a placeholder.

    Not every hit is a real leak -- an intermediate quantity can coincide with the
    final answer (a prefix that says "2 cases" when the answer is 2).  Dropping
    those tasks would unbalance the parity assignment, so the value itself is
    masked instead: the text stays readable, the answer is gone.
    """
    if not prefix:
        return prefix
    g = str(gold or "").strip()
    if not g:
        return prefix
    if re.fullmatch(r"-?\d+(\.\d+)?", g):
        return re.sub(rf"(?<![\w.]){re.escape(g)}(?![\w.])", REDACTION, prefix)
    return prefix.replace(g, REDACTION)


def apply_prefix_to_question(question, prefix):
    if not prefix:
        return question
    return (f"{question}\n\n[参考思路的开头，仅供组织思路；答案必须自行推导]\n{prefix}\n")


def expand_grouped(tasks, g, frac):
    """Expand each prompt into ``g`` copies and inject the prefix on even ones.

    The injection happens *after* the expansion, which is what makes the hint a
    within-group contrast (4 of 8 copies carry it).  Injecting before the
    expansion would give every copy the same prompt, the stratum means would
    coincide, and the stratified baseline would be a no-op -- the BFCL trap.

    Returns a new list of task dicts carrying ``rprefix_injected`` and
    ``rprefix_text``; the inputs are not modified.
    """
    out = []
    for t in tasks:
        pref = build_prefix(t.get("solution", ""), frac=frac)
        if pref and leaks_answer(pref, t["ground_truth"]):
            pref = redact_answer(pref, t["ground_truth"])      # mask the value
            if leaks_answer(pref, t["ground_truth"]):
                pref = None                                    # still dirty
        for j in range(g):
            if pref and j % 2 == 0:
                out.append({**t, "rprefix_injected": True, "rprefix_text": pref,
                            "question": apply_prefix_to_question(t["question"], pref)})
            else:
                out.append({**t, "rprefix_injected": False, "rprefix_text": None})
    return out


def leaks_answer(prefix, gold):
    """Sanity: the prefix must not contain the final answer.

    A bare substring test is far too strict for short numeric answers: "2" occurs
    inside "12" and "2x", and a first version of this check flagged 65/400
    prefixes.  Numbers therefore need word boundaries; longer expressions are
    compared as normalised substrings.
    """
    if not prefix:
        return False
    g = str(gold or "").strip()
    if not g:
        return False
    if _BOXED.search(prefix):
        return True
    if re.fullmatch(r"-?\d+(\.\d+)?", g):
        return re.search(rf"(?<![\w.]){re.escape(g)}(?![\w.])", prefix) is not None
    return g.replace(" ", "") in prefix.replace(" ", "")
