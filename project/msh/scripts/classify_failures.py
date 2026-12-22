"""Classify every failed trajectory into the coarse failure taxonomy (teacher-only, 0 GPU).

Track 0 of ``ducc_review/next_wave_plan.md`` needs the failure-mode distribution
over *all* failed trajectories, not only the 22 diagnosed panel states.  The
 139 sweep records already carry the teacher's one-sentence first-mistake
description (``meta["error"]``); this script maps each description to one of
``msh.taxonomy.COARSE_CLASSES`` with a second, label-only teacher call.  Keyword
mapping alone leaves ~43% in ``other`` (e.g. "attempted before establishing the
required app session" is an auth failure with no keyword), which is too coarse
for the 10%/20% decision in the plan.

Usage::

    python -m scripts.classify_failures \
        --records runs/b2/s3/feedback_kl_sweep_records.jsonl \
        --out runs/b2/s3/failure_taxonomy.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from msh.taxonomy import COARSE_CLASSES

DEFINITIONS = """- auth_or_token: authentication, login, session, token, credential, permission.
- wrong_endpoint_or_param: wrong API/endpoint, missing or invalid parameter, wrong API signature.
- premature_completion: stops, gives up, marks the task complete/failed, or declares success before the required work is done.
- incomplete_aggregation: uses only the first page / partial list, misses items, fails to aggregate all matching records.
- wrong_filter_or_selection: wrong filter, wrong item selected, ignores an existing record, picks the wrong entity.
- wrong_write_semantics: wrong create/update/delete semantics, overwrite vs append, wrong field content.
- wrong_output_format: wrong response structure, reports a summary instead of performing actions, wrong data shape.
- wrong_action_choice: chooses the wrong action category (e.g. deny instead of approve).
- other: none of the above."""

PROMPT = """Classify the first mistake an AppWorld agent made. Pick exactly one class.

Classes:
{defs}

The teacher's description of the first mistake:
{error}

Answer with JSON only: {{"category": "<one class name>", "reason": "<one short sentence>"}}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="JSONL with meta.error")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from msh.llm import ChatModel

    rows = [json.loads(line) for line in open(a.records) if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    teacher = ChatModel()
    out, counts, unparsed = [], {}, []
    for i, r in enumerate(rows, 1):
        err = str(r.get("meta", {}).get("error") or "").strip()
        if not err:
            unparsed.append({"task_id": r["task_id"], "why": "empty error"})
            continue
        try:
            reply = teacher.chat([{"role": "user", "content": PROMPT.format(
                defs=DEFINITIONS, error=err)}], tag="failure_taxonomy",
                max_tokens=a.max_tokens).content or ""
        except Exception as e:  # keep the sweep going
            unparsed.append({"task_id": r["task_id"], "why": repr(e)[:200]})
            continue
        cat = None
        m = re.search(r'"category"\s*:\s*"([^"]+)"', reply)
        if m:
            cat = m.group(1).strip()
        if cat not in COARSE_CLASSES:
            low = reply.lower()
            hits = [c for c in COARSE_CLASSES if c in low]
            cat = hits[0] if len(hits) == 1 else None
        if cat not in COARSE_CLASSES:
            unparsed.append({"task_id": r["task_id"], "why": reply[:200]})
            continue
        counts[cat] = counts.get(cat, 0) + 1
        mr = re.search(r'"reason"\s*:\s*"([^"]*)"', reply)
        out.append({"task_id": r["task_id"], "category": cat, "error": err,
                    "reason": mr.group(1) if mr else ""})
        if i % 20 == 0:
            print(json.dumps({"done": i, "counts": counts}, ensure_ascii=False), flush=True)

    n = sum(counts.values())
    dist = {k: {"n": v, "share": (v / n if n else 0.0)}
            for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}
    payload = {"n_classified": n, "n_input": len(rows), "distribution": dist,
               "unparsed": unparsed, "records": out}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps({"n_classified": n, "distribution": dist,
                      "n_unparsed": len(unparsed)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
