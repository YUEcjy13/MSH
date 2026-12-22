"""Teacher-only feedback sweep: build feedback-distillation records from failed rollouts.

Why this exists
---------------
The feedback-distillation route (HinT-SD, 2605.17873) needs, for every failed
trajectory, a short piece of corrective feedback plus the student's *own* failing
action.  The full MSH ladder also produces that, but it costs ~33.5 min/state
because every candidate action is verified with m*n counterfactual continuations.
E16 showed that most of those candidates are hopeless anyway: 8 of 17 records had
emission score ell = -log pi_theta(a) between 292 and 810 nats, i.e. the student
cannot emit them at temperature 1.0 whatever their Q.

For the *feedback* lane we do not need a verified repair -- we need feedback on
the step the student got wrong.  That is one teacher call per trajectory and no
GPU at all, so the sweep covers every failure in the split (136 of 174 on B2)
instead of the 17 that survived the ladder.  This is the cheapest way to grow
the internalisation signal by ~8x.

The resulting records have exactly the shape ``scripts/train_feedback_kl.py``
expects::

    {"task_id", "prefix": [messages], "target": "<the student's own action>",
     "feedback": "<=3 sentences>", "meta": {...}}

Two properties are enforced here:

* **Leakage**: the feedback must not introduce values the student has not seen
  and must not paraphrase a test assertion.  ``msh.infopolicy.audit_help`` is
  the same check the ladder uses on its L1-L3 help texts.
* **No privileged content**: the teacher sees the trajectory and the task
  instruction, never the reference solution and never the test requirements.
  The sweep deliberately does *not* call the locator, which does see the
  reference solution, so a sweep record cannot leak reference values.

The teacher is asked to name the step that first went wrong.  We keep only
feedbacks that refer to a step inside the trajectory and that pass the audit.

Usage::

    python -m scripts.feedback_sweep \
        --rollouts runs/b2/warm/seed100 runs/b2/warm/seed101 \
        --split train --out runs/b2/s3/feedback_sweep_records.jsonl \
        --texts-out runs/b2/s3/feedback_sweep_texts.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

PROMPT = """You are coaching an AI agent that solves AppWorld tasks by calling Python APIs.

Task instruction:
{instruction}

The agent's steps (its own code and what the environment returned):
{steps}

The run failed. Identify the **first** step where the agent made a mistake that
the later steps could not recover from, and write feedback the agent can act on.

Rules for the feedback:
- at most 3 short sentences;
- say what to check or reconsider, not what code to write;
- do NOT name any API, function, file, id, email, phone number, amount or any
  other concrete value, and do NOT quote code -- the agent can only use values
  it has already seen in the steps above;
- do not mention that it failed or that a reference solution exists.

Answer with JSON only:
{{"step": <int>, "error": "<one sentence>", "feedback": "<=3 sentences>"}}"""


def _steps_text(steps, max_chars: int = 900) -> str:
    """Compact rendering of the trajectory for the teacher (no test data)."""
    lines = []
    for s in steps:
        out = s.output if len(s.output) <= max_chars else s.output[:max_chars] + "...[truncated]"
        lines.append(f"### Step {s.index}\n```python\n{s.code}\n```\nOutput:\n```\n{out}\n```")
    return "\n\n".join(lines)


def _visible_context(steps) -> str:
    """Everything the student has seen, used for the leakage audit."""
    parts = []
    for s in steps:
        parts.append(str(s.output or ""))
        parts.append(str(s.code or ""))
    return "\n".join(parts)


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("no JSON object in teacher reply")
    return json.loads(m.group(0))


def _prefix_messages(traj, k: int, init_messages: list[dict]) -> list[dict]:
    """Deployment context up to (not including) step k.

    Uses the agent's own ``history`` so the record matches exactly what the
    model saw at deployment (same rendering of the assistant turn and of the
    observation), including the context-budget fitting.
    """
    from msh.agent import ReactCodeAgent
    return ReactCodeAgent.history(init_messages, traj.steps[:k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True,
                    help="directories with trajectory json files (one per rollout seed)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True, help="JSONL of feedback-distillation records")
    ap.add_argument("--texts-out", default="", help="JSON of the raw teacher feedback")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--skip-existing", default="",
                    help="JSONL of records already produced; their task ids are skipped, "
                         "so a retry with a larger --max-tokens only fills the misses")
    ap.add_argument("--skip-existing-texts", default="",
                    help="JSON of texts already produced (task ids are skipped too)")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--dry-run", action="store_true",
                    help="only report how many failed trajectories would be swept")
    a = ap.parse_args()

    from msh.config import setup_appworld_root
    from msh.infopolicy import audit_help
    from msh.llm import ChatModel
    from msh.splits import load_splits
    from msh.trace import Trajectory

    setup_appworld_root()
    split_ids = set(load_splits()[a.split])

    # Collect failed trajectories, newest rollout last (so the last failure of a
    # task is the one that is repaired; earlier seeds of the same task are kept
    # as extra samples but the task id is recorded for provenance).
    trajs = []
    seen_files = set()
    for root in a.rollouts:
        for p in sorted(glob.glob(f"{root}/**/*.json", recursive=True)):
            if p in seen_files:
                continue
            seen_files.add(p)
            try:
                tr = Trajectory.load(p)
            except Exception:
                continue
            if tr.task_id not in split_ids or tr.success is not False or not tr.steps:
                continue
            trajs.append((p, tr))
    if a.limit:
        trajs = trajs[:a.limit]

    print(json.dumps({"failed_trajectories": len(trajs),
                      "unique_tasks": len({t.task_id for _, t in trajs})},
                     ensure_ascii=False), flush=True)
    if a.dry_run:
        return

    done: set[str] = set()
    for p in [a.skip_existing, a.skip_existing_texts]:
        if not p or not Path(p).exists():
            continue
        if p.endswith(".jsonl"):
            for line in Path(p).read_text().splitlines():
                if line.strip():
                    done.add(json.loads(line)["task_id"])
        else:
            done.update(json.loads(Path(p).read_text()).keys())

    teacher = ChatModel()
    texts: dict[str, str] = {}
    rows, skipped = [], {"not_failed": 0, "teacher_error": 0, "bad_step": 0,
                         "leak": 0, "no_feedback": 0, "init_error": 0, "exists": 0}
    import shutil
    import uuid
    from appworld import AppWorld
    from msh.agent import ReactCodeAgent
    from msh.config import DATA_ROOT

    _cache: dict[str, tuple[list[dict], str]] = {}

    def task_context(task_id: str, seed):
        """Initial chat messages + task instruction, opened once per task."""
        key = f"{task_id}"
        if key not in _cache:
            exp = f"msh_sweep/{uuid.uuid4().hex[:12]}"
            with AppWorld(task_id=task_id, experiment_name=exp, random_seed=seed) as w:
                agent = ReactCodeAgent(max_steps=a.max_steps)
                init = agent.initial_messages(w)
                instruction = w.task.instruction
            shutil.rmtree(DATA_ROOT / "experiments" / "outputs" / exp, ignore_errors=True)
            _cache[key] = (init, instruction)
        return _cache[key]

    for path, tr in trajs:
        key = f"{tr.task_id}"
        if tr.task_id in done:
            skipped["exists"] += 1
            continue
        try:
            init, instruction = task_context(tr.task_id, tr.seed)
        except Exception as e:
            skipped["init_error"] += 1
            print(json.dumps({"task": tr.task_id, "init_error": repr(e)[:200]}, ensure_ascii=False))
            continue
        try:
            data = _parse_json(teacher.chat(
                [{"role": "user", "content": PROMPT.format(
                    instruction=instruction, steps=_steps_text(tr.steps))}],
                tag="feedback_sweep", max_tokens=a.max_tokens).content or "")
        except Exception as e:
            skipped["teacher_error"] += 1
            print(json.dumps({"task": tr.task_id, "error": repr(e)[:200]}, ensure_ascii=False))
            continue
        try:
            k = int(data.get("step", -1))
        except Exception:
            k = -1
        feedback = str(data.get("feedback") or "").strip()
        if not (0 <= k < len(tr.steps)) or not feedback:
            skipped["bad_step" if not feedback else "no_feedback"] += 1
            continue
        # Leakage audit with the same checker the ladder uses.  The feedback is
        # shown at the prefix *before* step k, so only steps[:k] are visible:
        # using the whole trajectory would let a value that first appears in a
        # later observation pass the audit and leak the future into training.
        rep = audit_help(tr.task_id, feedback, _visible_context(tr.steps[:k]), level=2)
        if not rep.ok:
            skipped["leak"] += 1
            texts[key] = feedback
            continue
        target = tr.steps[k].assistant or ""
        if not target.strip():
            skipped["no_feedback"] += 1
            continue
        texts[key] = feedback
        rows.append({
            "task_id": tr.task_id,
            "prefix": _prefix_messages(tr, k, init),
            "target": target,
            "feedback": feedback,
            "meta": {"k_star": k, "error": data.get("error", ""),
                     "source": "feedback_sweep", "split": a.split,
                     "rollout": Path(path).name},
        })

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.texts_out:
        Path(a.texts_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.texts_out).write_text(json.dumps(texts, ensure_ascii=False, indent=1))
    print(json.dumps({"n_records": len(rows), "skipped": skipped,
                      "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
