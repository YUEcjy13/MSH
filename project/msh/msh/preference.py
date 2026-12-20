"""Minimal-edit views of a repair: what actually differs from the student's own action.

Why this module exists
----------------------
P0-4 measured, for every accepted repair action ``a*``:

* ``a*`` is long (40-553 tokens, median 240);
* its sequence-level NLL under theta0 is huge (median 142 nats), so at
  temperature 1.0 the probability of emitting it verbatim is ``exp(-ell)`` =
  1e-8 or zero for 13 of 17 states;
* **but** under teacher forcing the argmax already matches ``a*`` on 67-100% of
  the tokens (median 86%), and the divergence happens at token 0.

So ``a*`` is *mostly what the student would have written anyway*, with a small
number of differing tokens -- and plain SFT on ``a*`` pushes the model towards an
arbitrary realisation of the shared 80%, which is why the trained states got
**worse** than warm-only (12.50 vs 14.71 sampling, 5.88 vs 17.65 greedy).

This module turns that observation into data: it diffs ``a*`` against the
student's own action at the same state and exposes

* :func:`diff_spans` -- the character spans of ``a*`` that differ, so a trainer
  can supervise **only** the edit (``SFTDataset`` honours ``assistant_loss[].spans``);
* :func:`build_preference_pairs` -- ``(chosen=a*, rejected=a_own)`` pairs at the
  same context, for a preference objective (DPO/RPO), which needs the model only
  to *prefer* the repair, not to reproduce it verbatim.

Both need the student's original action, i.e. the failed trajectory the repair was
built from (``RepairResult`` stores the spliced trajectory, not the original).
"""

from __future__ import annotations

import difflib
import re

_TOKEN = re.compile(r"\w+|\s+|[^\w\s]")


def _units(text: str) -> list[str]:
    """Split into word/whitespace/punctuation units so the diff is token-like."""
    return _TOKEN.findall(text or "")


def diff_spans(chosen: str, rejected: str, context: int = 0) -> list[tuple[int, int]]:
    """Character spans of ``chosen`` that are not shared with ``rejected``.

    ``context`` optionally widens every span by that many characters on both
    sides (useful when the differing token is a name and the surrounding syntax
    should be supervised too).  Spans are returned in ``chosen`` coordinates,
    merged and sorted.
    """
    a, b = _units(chosen), _units(rejected)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    spans: list[tuple[int, int]] = []
    pos = 0
    starts = []
    for u in a:
        starts.append(pos)
        pos += len(u)
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag == "equal" or i1 == i2:
            continue
        s = starts[i1]
        e = starts[i2 - 1] + len(a[i2 - 1])
        spans.append((s, e))
    if context:
        spans = [(max(0, s - context), min(len(chosen), e + context)) for s, e in spans]
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def diff_stats(chosen: str, rejected: str) -> dict:
    """How much of ``chosen`` is a genuine edit (for reports and gating)."""
    spans = diff_spans(chosen, rejected)
    edited = sum(e - s for s, e in spans)
    total = max(len(chosen), 1)
    return {"n_spans": len(spans), "edited_chars": edited, "total_chars": len(chosen),
            "edited_share": edited / total,
            "chosen_units": len(_units(chosen)), "rejected_units": len(_units(rejected))}


def own_action(failed_traj, k_star: int) -> str | None:
    """The student's own (failing) action at ``k_star`` of a failed trajectory."""
    steps = getattr(failed_traj, "steps", None)
    if steps is None and isinstance(failed_traj, dict):
        steps = failed_traj.get("steps")
    if not steps or k_star is None or not (0 <= k_star < len(steps)):
        return None
    step = steps[k_star]
    return step.get("assistant") if isinstance(step, dict) else getattr(step, "assistant", None)


def build_preference_pairs(repairs: list[dict], trajectories: dict, view: str = "context_only",
                           context: int = 0) -> list[dict]:
    """Emit one preference record per repaired state.

    ``trajectories`` maps ``task_id`` to the **failed** trajectory (object or json)
    the repair was produced from; states without it are skipped and counted.

    Each record is ``{"task_id", "messages", "chosen", "rejected", "chosen_spans",
    "meta"}`` where ``messages`` is the context up to (not including) the decisive
    step, so both sides share the prompt exactly.  ``chosen_spans`` are the
    differing character spans inside ``chosen`` (``[]`` when the two actions are
    identical, which means the state contributes no preference signal at all).
    """
    out: list[dict] = []
    skipped = 0
    for rep in repairs:
        if rep.get("status") != "repaired":
            continue
        tid = str(rep.get("task_id"))
        k = rep.get("k_star")
        traj = trajectories.get(tid)
        if traj is None or k is None:
            skipped += 1
            continue
        own = own_action(traj, int(k))
        spliced = rep.get("spliced") or {}
        s_steps = spliced.get("steps") if isinstance(spliced, dict) else None
        if not s_steps or not (0 <= int(k) < len(s_steps)):
            skipped += 1
            continue
        chosen = s_steps[int(k)].get("assistant")
        if not chosen or not own:
            skipped += 1
            continue
        # context: everything before the decisive step, identical on both sides
        steps = getattr(traj, "steps", None) or (traj.get("steps") if isinstance(traj, dict) else [])
        msgs: list[dict] = []
        for st in steps[: int(k)]:
            if isinstance(st, dict):
                msgs.append({"role": "assistant", "content": st.get("assistant", "")})
                obs = st.get("observation")
                if obs is not None:
                    msgs.append({"role": "user", "content": obs})
        rec = {
            "task_id": tid,
            "messages": msgs,
            "chosen": chosen,
            "rejected": own,
            "chosen_spans": diff_spans(chosen, own, context=context),
            "meta": {"msh_k_star": int(k), "msh_level": rep.get("chosen_level"),
                     "msh_category": rep.get("category"),
                     "view": view, **diff_stats(chosen, own)},
        }
        out.append(rec)
    for rec in out:
        rec["meta"]["n_pairs"] = len(out)
        rec["meta"]["n_skipped"] = skipped
    return out
