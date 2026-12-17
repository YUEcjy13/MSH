"""Collect Harness-Zero-style reviewed trajectories and their SFT data.

  MSH_STUDENT=vllm python -m scripts.collect_hz --src runs/g1_rollout_train_sft_10scen --n 5 --out data/sft/hz_smoke.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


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
    from msh.llm import ChatModel
    from msh.reviewer import Reviewer
    from msh.splice import to_sft_record
    from msh.students import student
    from msh.trace import Trajectory
    from scripts.export_sft import _initial_messages

    teacher = ChatModel()
    reviewer = Reviewer(teacher)
    policy, meter = student(temperature=1.0)
    traj_out = Path(a.traj_out or (str(Path(a.out).parent) + "/hz_trajs"))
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
        review_start = len(reviewer.log)
        agent = ReactCodeAgent(max_steps=a.max_steps, reviewer=reviewer)
        tr = agent.run_episode(t.task_id, policy, student_name="hz", seed=t.seed)
        this_log = reviewer.log[review_start:]
        tr.meta["reviewer_log"] = this_log
        tr.save(traj_out / f"{t.task_id}.json")
        row = {"task_id": t.task_id, "success": bool(tr.success), "steps": len(tr.steps),
               "replacements": sum(1 for x in this_log if x.get("decision") == "REPLACE")}
        rows.append(row)
        if tr.success:
            init = _initial_messages(tr.task_id, tr.seed, a.max_steps)
            rec = to_sft_record(tr, init)
            rec["split"] = "train"
            rec["weight"] = 1.0
            rec["meta"]["hz_reviewed"] = True
            records.append(rec)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"src": a.src, "n": len(fails), "kept": len(records),
               "success": sum(r["success"] for r in rows),
               "reviewer_calls": len(reviewer.log),
               "replacements": sum(1 for x in reviewer.log if x.get("decision") == "REPLACE"),
               "teacher": teacher.meter.as_dict(), "student": meter.meter.as_dict()}
    (out.parent / (out.stem + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
