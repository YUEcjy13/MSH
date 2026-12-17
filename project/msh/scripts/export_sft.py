"""Export successful AppWorld trajectories as SFT JSONL (warm-start / MSH data).

The trajectory stores steps but not the initial chat messages; AppWorld is
reset once per task to rebuild them. Only ``success=True`` trajectories whose
task ids belong to the requested split are used. No reference solution or test
data is read.

Output record:
  task_id, split, messages, assistant_loss, meta, weight
``assistant_loss`` is the list consumed by scripts.train_sft; ``weight`` is 1.0
for warm-start and exp(-kappa/T_w) for MSH-repaired records later.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import uuid
from pathlib import Path


def sanitize_assistant(content: str) -> str:
    """Strip non-H0 markup but keep the API student's planning text.

    Some deepseek-v4-flash trajectories wrap their visible planning in
    ``<soapnote>``/``</think>``.  Dropping that prefix removes the only
    natural-language plan in the trajectory and leaves the student with bare
    code.  Remove the tags, keep the text: it is valuable supervision for the
    H0 "thought + code" action format.
    """
    text = content
    for tag in ("<soapnote>", "</soapnote>", "<think>", "</think>"):
        text = text.replace(tag, "")
    return text.strip()


def _initial_messages(task_id: str, seed: int | None, max_steps: int = 40, harness_suffix: str = ""):
    from appworld import AppWorld

    from msh.agent import ReactCodeAgent
    from msh.config import DATA_ROOT

    exp = f"msh_export/{uuid.uuid4().hex[:12]}"
    with AppWorld(task_id=task_id, experiment_name=exp, random_seed=seed) as world:
        init = ReactCodeAgent(max_steps=max_steps, harness_suffix=harness_suffix).initial_messages(world)
    shutil.rmtree(DATA_ROOT / "experiments" / "outputs" / exp, ignore_errors=True)
    return init


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory of trajectory JSON files")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True, help="output JSONL")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--weight", type=float, default=1.0, help="default SFT weight")
    ap.add_argument("--loss-mode", default="full", choices=["full", "code_only"],
                    help="train the whole assistant message or only its code block")
    a = ap.parse_args()

    from msh.config import PROJECT_ROOT
    from msh.splice import to_sft_record
    from msh.trace import Trajectory

    split_ids = set(json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())[a.split])
    paths = sorted(glob.glob(f"{a.src}/*.json"))
    rows, skipped, errors = [], 0, 0
    for p in paths:
        try:
            tr = Trajectory.load(p)
        except Exception:
            errors += 1
            continue
        if tr.task_id not in split_ids or tr.success is not True or not tr.steps:
            skipped += 1
            continue
        try:
            init = _initial_messages(tr.task_id, tr.seed, a.max_steps)
            rec = to_sft_record(tr, init)
            for msg in rec.get("messages", []):
                if msg.get("role") == "assistant":
                    msg["content"] = sanitize_assistant(msg.get("content", ""))
            if a.loss_mode == "code_only":
                for segment in rec.get("assistant_loss", []):
                    segment["mode"] = "code_only"
        except Exception as e:  # keep the batch going; report the task
            errors += 1
            print(json.dumps({"task": tr.task_id, "error": repr(e)[:300]}, ensure_ascii=False))
            continue
        rec["split"] = a.split
        rec["weight"] = a.weight
        rows.append(rec)
        if a.limit and len(rows) >= a.limit:
            break

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "src": a.src,
        "split": a.split,
        "out": str(out),
        "kept": len(rows),
        "skipped": skipped,
        "errors": errors,
        "total_files": len(paths),
        "tasks": [r["task_id"] for r in rows],
    }
    (out.parent / (out.stem + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
