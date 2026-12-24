"""A1: dense (action, state) phase diagram — teacher proposes several repairs
for every failed trajectory; only forward scores are measured (no verification).

Writes an SFT-format JSONL (prefix + candidate action) for `probe_repair_nll`
and a JSON summary.  Teacher-only: no GPU.

Usage::

    python -m scripts.a1_dense \
        --records runs/b2/s3/feedback_kl_sweep_records.jsonl \
        --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
        --out runs/b2/s3/a1_candidates.jsonl --summary runs/b2/s3/a1_summary.json \
        --n 3 --max-tokens 4000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.agent import extract_code

PROMPT = """You are fixing one step of an AppWorld agent trajectory.

Task instruction:
{instruction}

The agent's steps before the decision point:
{steps}

The run failed. Write one Python API call that repairs this step, in a ```python block.
Use only values visible in the trajectory; no loops or imports; no explanation."""


def steps_text(messages, max_chars=1000):
    parts = []
    for m in messages:
        c = str(m.get("content") or "")
        if len(c) > max_chars:
            c = c[:max_chars] + "...[truncated]"
        parts.append(f"[{m.get('role')}]\n{c}")
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--repairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from msh.llm import ChatModel

    rows = [json.loads(l) for l in open(a.records) if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    teacher = ChatModel()
    out, summary = [], {}
    for i, r in enumerate(rows, 1):
        tid = r["task_id"]
        k = int((r.get("meta") or {}).get("k_star", -1))
        if k < 0:
            summary[tid] = {"error": "no k_star"}
            continue
        prefix = r["prefix"]
        instr = next((m["content"] for m in prefix if m.get("role") == "user"), "")
        got = 0
        for c in range(a.n):
            try:
                reply = teacher.chat([{"role": "user", "content": PROMPT.format(
                    instruction=instr, steps=steps_text(prefix))}],
                    tag="a1_dense", max_tokens=a.max_tokens, temperature=0.8).content or ""
            except Exception as e:
                continue
            code, assistant = extract_code(reply)
            if not code:
                lines = [x.strip() for x in reply.splitlines() if "apis." in x]
                if len(lines) == 1:
                    code, assistant = lines[0], lines[0]
            if not code:
                continue
            out.append({"task_id": f"{tid}@a1c{c}", "messages": prefix + [
                {"role": "assistant", "content": assistant}],
                "assistant_loss": [{"message_index": len(prefix), "mode": "full"}],
                "meta": {"repair_only": True, "task": tid, "k_star": k,
                         "candidate": c, "source": "a1"}})
            got += 1
        summary[tid] = {"k": k, "candidates": got}
        if i % 10 == 0:
            print(json.dumps({"i": i, "n_candidates": len(out)}, ensure_ascii=False), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({"n_tasks": len(rows), "n_candidates": len(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
