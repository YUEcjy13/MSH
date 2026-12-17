"""Component-aware training-data cleanup (v0.3.1 §5.5).

When training data is generated under a deployment harness H_t, a component
from the same failure cluster may have injected text into the trajectory.  If
that text is left in, the student can learn "use the component" instead of the
underlying behaviour.  Before writing an internalization record, remove the
same-cluster component text; keep other clusters' components because they are
still present at deployment.

If removal leaves an assistant action nonsensical (it referred to the removed
text), mark that segment ``code_only`` or drop it.  This module is pure and
CPU-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from msh.harness import Component


def _variants(text: str) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    out = {t, f"- {t}", f"[Harness rules]\n- {t}", f"[Recovery note]\n- {t}"}
    return sorted(out, key=len, reverse=True)


def strip_text(text: str, components: list[Component]) -> tuple[str, list[str]]:
    """Remove component text from a message/observation string."""
    removed = []
    out = text or ""
    for c in components:
        for v in _variants(c.text):
            if v and re.search(re.escape(v), out, flags=re.IGNORECASE):
                out = re.sub(re.escape(v), "", out, flags=re.IGNORECASE)
                removed.append(c.id)
                break
    # collapse only whitespace introduced by removal; keep code/output layout
    out = out.replace("\n\n\n", "\n\n").strip()
    return out, sorted(set(removed))


def strip_component_messages(messages: list[dict], components: list[Component],
                             cluster: str | None = None) -> tuple[list[dict], list[str]]:
    """Strip same-cluster externalized component text from a chat record."""
    selected = [
        c for c in components
        if c.active and c.source == "msh_externalized" and (cluster is None or c.cluster == cluster)
    ]
    if not selected:
        return [dict(m) for m in messages], []
    removed: list[str] = []
    out = []
    for msg in messages:
        content = msg.get("content", "")
        new_content, r = strip_text(content, selected)
        removed.extend(r)
        m = dict(msg)
        m["content"] = new_content
        out.append(m)
    return out, sorted(set(removed))


@dataclass
class CleanupResult:
    record: dict
    removed: list[str]
    dropped_segments: int
    code_only_segments: int


def clean_sft_record(record: dict, harness, cluster: str | None = None) -> CleanupResult:
    """Remove same-cluster component text and fix the loss mask.

    ``record`` is the dict produced by ``msh.splice.to_sft_record``.  The
    component texts are removed from every message; assistant segments that
    become empty are dropped, and segments whose thought referenced a removed
    component become ``code_only``.
    """
    comps = harness.active() if harness is not None else []
    old_messages = record.get("messages", [])
    messages, removed = strip_component_messages(old_messages, comps, cluster=cluster)
    if not removed:
        return CleanupResult(record=dict(record), removed=[], dropped_segments=0, code_only_segments=0)

    old_segments = record.get("assistant_loss", [])
    new_segments = []
    dropped = code_only = 0
    for seg in old_segments:
        idx = seg.get("message_index")
        if idx is None or idx >= len(messages):
            dropped += 1
            continue
        msg = messages[idx]
        if msg.get("role") == "assistant" and not (msg.get("content") or "").strip():
            dropped += 1
            continue
        new_seg = dict(seg)
        if msg.get("role") == "assistant":
            # The thought may have referred to the removed component; keep the
            # code block's supervision only.
            old_content = old_messages[idx].get("content", "") if idx < len(old_messages) else ""
            if old_content != (msg.get("content") or "") and removed:
                new_seg["mode"] = "code_only"
                code_only += 1
        new_segments.append(new_seg)

    rec = dict(record)
    rec["messages"] = messages
    rec["assistant_loss"] = new_segments
    rec.setdefault("meta", {})
    rec["meta"] = dict(rec["meta"])
    rec["meta"]["component_ids_removed"] = removed
    rec["meta"]["component_cluster"] = cluster
    return CleanupResult(record=rec, removed=removed, dropped_segments=dropped,
                         code_only_segments=code_only)


def same_cluster_components(harness, cluster: str) -> list[Component]:
    return [c for c in harness.active()
            if c.source == "msh_externalized" and c.cluster == cluster]
