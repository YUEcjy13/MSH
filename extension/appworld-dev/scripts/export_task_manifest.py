#!/usr/bin/env python3
"""Export a manifest for generated B2 tasks without claiming a split assignment."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
OUT = BASE / "manifests" / "b2_task_manifest.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    split_manifest_path = BASE / "manifests" / "b2_split_manifest.json"
    family_splits = {}
    if split_manifest_path.exists():
        family_splits = json.loads(split_manifest_path.read_text()).get("family_splits", {})
    family_metadata = json.loads((BASE / "manifests" / "family_metadata.json").read_text())[
        "families"
    ]
    rows = []
    for task_dir in sorted(TASKS.iterdir()):
        if not task_dir.is_dir():
            continue
        specs_path = task_dir / "specs.json"
        gt = task_dir / "ground_truth"
        if not specs_path.exists() or not gt.exists():
            continue
        specs = json.loads(specs_path.read_text())
        metadata = json.loads((gt / "metadata.json").read_text())
        test_data = json.loads((gt / "test_data.json").read_text())
        generator_id = task_dir.name.rsplit("_", 1)[0]
        rows.append(
            {
                "task_id": task_dir.name,
                "generator_id": generator_id,
                "template_family": generator_id,
                "split": family_splits.get(generator_id, "unassigned_dev_pool"),
                "instruction": specs["instruction"],
                "db_version": specs["db_version"],
                "supervisor_email": specs["supervisor"]["email"],
                "validation_passed": metadata.get("validation_passed"),
                "num_tests": len(test_data) if test_data else None,
                "no_op_pass_count": sum(1 for item in (test_data or []) if item["label"] == "no_op_pass"),
                "difficulty_numeric": metadata.get("difficulty"),
                "difficulty_label": family_metadata.get(generator_id, {}).get("difficulty_label"),
                "difficulty_score_total": sum(
                    family_metadata.get(generator_id, {}).get("scores", [])
                ),
                "semantic_family": family_metadata.get(generator_id, {}).get("semantic_family"),
                "evaluation_role": family_metadata.get(generator_id, {}).get("evaluation_role"),
                "final_eligible": family_metadata.get(generator_id, {}).get("final_eligible"),
                "hashes": {
                    "solution_sha256": digest(gt / "solution.py"),
                    "evaluation_sha256": digest(gt / "evaluation.py"),
                    "generator_sha256": digest(gt / "generator.py"),
                    "public_data_sha256": digest(gt / "public_data.json"),
                    "private_data_sha256": digest(gt / "private_data.json"),
                },
            }
        )
    payload = {
        "note": "Development-only tasks; split unassigned; not official benchmark tasks.",
        "root": str(ROOT),
        "tasks": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} with {len(rows)} tasks")


if __name__ == "__main__":
    main()
