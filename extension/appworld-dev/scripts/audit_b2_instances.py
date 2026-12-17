#!/usr/bin/env python3
"""Instance-level structural and no-op audit for the B2 pool.

For every task instance (not just one representative per family):
  * specs / solution / evaluation exist and validation_passed is true;
  * target private lists are non-empty where present;
  * the verifier rejects the unchanged initial state (no-op).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from appworld.apps.lib.models.db import CachedDBHandler
from appworld.collections.models import ModelCollection, ModelCollectionPair
from appworld.evaluator import TestTracker
from appworld.task import Task

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
OUT = BASE / "manifests" / "b2_instance_audit.json"


def noop_rejected(task: Task) -> tuple[bool, list[str]]:
    start = task.model_collection
    pair = ModelCollectionPair(
        start_db_home_path=start.from_db_home_path,
        start_model_collection=start,
        end_db_home_path=start.from_db_home_path,
        end_model_collection=start,
    )
    main_user = start.admin.MainUser.find_one(**task.supervisor)
    tracker = TestTracker(
        test_data=task.ground_truth.test_data,
        difficulty=task.ground_truth.metadata["difficulty"],
        suppress_errors=True,
    )
    task.ground_truth.evaluation_module().evaluate(
        test=tracker,
        public_data=task.ground_truth.public_data,
        private_data=task.ground_truth.private_data,
        main_user=main_user,
        models=pair,
        ground_truth_answer=task.ground_truth.answer,
    )
    failed = [failure["requirement"] for failure in tracker.failures]
    CachedDBHandler.reset()
    return (not tracker.success), failed


def main() -> None:
    rows = []
    errors = []
    for specs_path in sorted(TASKS.glob("*/specs.json")):
        task_id = specs_path.parent.name
        task_dir = specs_path.parent
        gt = task_dir / "ground_truth"
        missing = [name for name in ("solution.py", "evaluation.py", "private_data.json")
                   if not (gt / name).exists()]
        specs = json.loads(specs_path.read_text())
        instruction = specs.get("instruction", "")
        metadata_path = gt / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        validation = bool(metadata.get("validation_passed"))
        private = json.loads((gt / "private_data.json").read_text())
        target_lists = {
            key: value for key, value in private.items()
            if key.endswith("_ids") and isinstance(value, list)
        }
        empty_targets = [key for key, value in target_lists.items() if not value]
        try:
            task = Task.load(task_id=task_id, storage_type="memory", ground_truth_mode="full")
            rejected, failed = noop_rejected(task)
        except Exception as exc:  # noqa: BLE001 - report, do not stop the sweep
            rejected, failed = False, []
            errors.append({"task_id": task_id, "error": repr(exc)[:300]})
        row = {
            "task_id": task_id,
            "family": task_id.rsplit("_", 1)[0],
            "instruction_nonempty": bool(instruction.strip()),
            "missing_files": missing,
            "validation_passed": validation,
            "empty_target_lists": empty_targets,
            "noop_rejected": rejected,
            "noop_failed_requirements": len(failed),
        }
        if missing or not instruction.strip() or not validation or empty_targets or not rejected:
            errors.append({"task_id": task_id, "row": row})
        rows.append(row)

    payload = {
        "n_tasks": len(rows),
        "n_errors": len(errors),
        "n_noop_rejected": sum(row["noop_rejected"] for row in rows),
        "errors": errors,
        "tasks": rows,
        "note": ("No-op uses the unchanged starting ModelCollection as both start "
                 "and end. Every task must reject it. This audit does not replace "
                 "per-family negative/alternative tests or reference replay."),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("n_tasks", "n_errors", "n_noop_rejected")},
                     ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
