"""Collect PSP-SFT data: task-level hint -> student rerun -> retained-hint SFT.

  MSH_STUDENT=vllm python -m scripts.collect_psp --src runs/g1_rollout_train_sft_10scen --n 5 --out data/sft/psp_smoke.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import uuid
from pathlib import Path


def _instruction(task_id: str, seed: int | None) -> str:
    from appworld import AppWorld
    from msh.config import DATA_ROOT

    exp = f"msh_psp_instr/{uuid.uuid4().hex[:12]}"
    with AppWorld(task_id=task_id, experiment_name=exp, random_seed=seed) as w:
        text = w.task.instruction
    shutil.rmtree(DATA_ROOT / "experiments" / "outputs" / exp, ignore_errors=True)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj-out", default="")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    from msh.agent import ReactCodeAgent
    from msh.infopolicy import audit_help
    from msh.llm import ChatModel
    from msh.psp import make_task_hint
    from msh.splice import to_sft_record
    from msh.students import student
    from msh.trace import Trajectory
    from scripts.export_sft import _initial_messages

    teacher = ChatModel()
    student_policy, meter = student(temperature=1.0)
    traj_out = Path(a.traj_out or (str(Path(a.out).parent) + "/psp_trajs"))
    traj_out.mkdir(parents=True, exist_ok=True)

    fails = []
    for p in sorted(glob.glob(f"{a.src}/*.json")):
        if p.endswith("summary.json"):
            continue
        try:
            t = Trajectory.load(p)
        except Exception:
            continue
        if t.success is False and (not a.only or t.task_id in a.only.split(",")):
            fails.append(t)
    fails = fails[: a.n]

    rows, records = [], []
    for t in fails:
        instruction = _instruction(t.task_id, t.seed)
        hint = make_task_hint(teacher, t, instruction)
        report = audit_help(t.task_id, hint, "\n".join(s.assistant + s.output for s in t.steps), level=2)
        agent = ReactCodeAgent(max_steps=a.max_steps, harness_suffix=hint)
        tr = agent.run_episode(t.task_id, student_policy, student_name="psp", seed=t.seed)
        tr.meta["psp_hint"] = hint
        tr.meta["psp_audit_ok"] = report.ok
        tr.save(traj_out / f"{t.task_id}.json")
        row = {"task_id": t.task_id, "success": bool(tr.success), "steps": len(tr.steps),
               "audit_ok": report.ok, "hint_chars": len(hint)}
        rows.append(row)
        if tr.success:
            init = _initial_messages(tr.task_id, tr.seed, a.max_steps, harness_suffix=hint)
            rec = to_sft_record(tr, init)
            rec["split"] = "train"
            rec["weight"] = 1.0
            rec["meta"].update({"psp_hint": hint, "psp_audit_ok": report.ok})
            records.append(rec)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"src": a.src, "n": len(fails), "kept": len(records),
               "success": sum(r["success"] for r in rows), "audit_ok": sum(r["audit_ok"] for r in rows),
               "teacher": teacher.meter.as_dict(), "student": meter.meter.as_dict()}
    (out.parent / (out.stem + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
