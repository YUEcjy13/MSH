"""E9: ask the teacher for the shortest repairing action and verify it.

For each of the 17 repaired states: the teacher sees the task instruction and
the steps before the decision point (no reference solution) and writes the
shortest possible single API call.  The call is spliced at k* and verified with
three unaided continuations (Q_hat >= 0.5).  Verified actions are written in
the probe format so `probe_repair_nll` can measure their ell/L.

Requires a running vLLM student (theta0 alias), AppWorld, and teacher access.

Usage::

    python -m scripts.e9_propose \
        --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
        --records runs/b2/s3/p0fix_star_only.jsonl \
        --rollouts runs/b2/warmstart_rollout_s100 \
        --alias theta0 --out runs/b2/s3/e9_short.jsonl \
        --summary runs/b2/s3/e9_summary.json --n 3
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

from msh.agent import extract_code
from msh.trace import Step, Trajectory

PROMPT = """You are fixing one step of an AppWorld agent trajectory.

Task instruction:
{instruction}

The agent's steps before the decision point:
{steps}

The run failed. Write the SHORTEST possible repair: exactly one Python API call.

Rules:
- exactly one `apis.<app>.<function>(...)` call; no loops, no imports, no print,
  no multi-line scripts;
- use only values already visible in the trajectory (ids, names, amounts);
  never invent ids;
- if authentication is needed, output the single `apis.<app>.login(...)` call;
- answer with one ```python code block and nothing else.

The call must let the agent finish the task after this step."""


def _steps_text(messages: list[dict], max_chars: int = 1200) -> str:
    parts = []
    for m in messages:
        c = str(m.get("content") or "")
        if len(c) > max_chars:
            c = c[:max_chars] + "...[truncated]"
        parts.append(f"[{m.get('role')}]\n{c}")
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", required=True)
    ap.add_argument("--records", required=True, help="p0fix_star_only.jsonl")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--alias", default="theta0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--q-min", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--task-ids", default="", help="comma-separated subset for retries")
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--propose-only", action="store_true",
                    help="teacher-only stage: write candidate actions, no GPU/AppWorld")
    ap.add_argument("--candidates", default="",
                    help="verify this JSON of teacher proposals instead of calling the teacher")
    a = ap.parse_args()

    from msh.counterfactual import estimate_q
    from msh.llm import ChatModel

    reps = {r["task_id"]: r for r in json.load(open(a.repairs))
            if r.get("status") == "repaired"}
    if a.task_ids:
        keep = {x for x in a.task_ids.split(",") if x}
        reps = {k: v for k, v in reps.items() if k in keep}
    recs = {json.loads(l)["task_id"].split("@")[0]: json.loads(l)
            for l in open(a.records) if l.strip()}
    cands = json.load(open(a.candidates)) if a.candidates else {}
    teacher = None if a.candidates else ChatModel()

    def traj_for(tid: str) -> Trajectory | None:
        fs = glob.glob(f"{a.rollouts}/**/{tid}.json", recursive=True)
        return Trajectory.load(fs[0]) if fs else None

    rows, summary = [], {}
    for tid, r in sorted(reps.items()):
        k = int(r["k_star"])
        rec = recs.get(tid)
        if rec is None:
            summary[tid] = {"error": "missing record"}
            continue
        prefix = rec["messages"][:-1]
        if cands:
            c = cands.get(tid)
            if not c:
                summary[tid] = {"error": "no candidate"}
                continue
            code, assistant = c.get("code", ""), c.get("assistant", "")
        else:
            instruction = next((m["content"] for m in prefix if m.get("role") == "user"), "")
            try:
                reply = teacher.chat([{"role": "user", "content": PROMPT.format(
                    instruction=instruction, steps=_steps_text(prefix))}],
                    tag="e9_short", max_tokens=a.max_tokens).content or ""
            except Exception as e:
                summary[tid] = {"error": repr(e)[:200]}
                continue
            code, assistant = extract_code(reply)
        if not code:
            # The teacher sometimes answers with a bare line instead of a fenced
            # block; accept a single line that actually calls an API.
            lines = [x.strip() for x in reply.splitlines() if "apis." in x]
            if len(lines) == 1:
                code, assistant = lines[0], lines[0]
        if not code:
            summary[tid] = {"error": "no code", "reply": reply[:500]}
            continue
        if a.propose_only:
            summary[tid] = {"k": k, "code": code, "assistant": assistant[:1000]}
            continue
        traj = traj_for(tid)
        if traj is None:
            summary[tid] = {"error": "missing trajectory", "code": code}
            continue
        act = Step(index=k, assistant=assistant, code=code, output="", source="teacher")
        try:
            est = estimate_q(traj, k, act, n=a.n, max_steps=a.max_steps,
                             workers=min(a.n, 4), model_name=a.alias,
                             harness_suffix="", hook_spec=[])
        except Exception as e:
            summary[tid] = {"error": "q: " + repr(e)[:200], "code": code}
            continue
        ok = est.q >= a.q_min
        summary[tid] = {"k": k, "q": est.q, "n": est.n, "verified": ok,
                        "code": code, "assistant": assistant[:1000]}
        if not ok:
            continue
        rows.append({"task_id": tid + "@e9", "messages": prefix + [
            {"role": "assistant", "content": assistant}],
            "assistant_loss": [{"message_index": len(prefix), "mode": "full"}],
            "meta": {"repair_only": True, "msh_k_star": k, "source": "e9"}})

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({"n_verified": len(rows), "n_states": len(reps)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
