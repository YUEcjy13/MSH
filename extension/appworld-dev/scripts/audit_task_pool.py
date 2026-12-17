#!/usr/bin/env python3
"""Family-level split audit for the B2 development task pool.

The unit of splitting is the template family, not the individual task id.  All
siblings from one generator must land in the same split.  Official test lists
are deliberately not read or used.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
OUT = BASE / "manifests" / "b2_split_manifest.json"

# Family-level assignment for the pilot pool.  cf6abd2 is the official
# generator, kept as a calibration/reference family rather than a custom split.
FAMILY_SPLITS = {
    "4c8e2a7": "eval",
    "5e3a9d2": "train",
    "7b2d9f1": "train",
    "9a1c4e2": "train",
    "e1a7c3d": "dev",
    "e2f4b8a": "dev",
    "f3b7d2a": "dev",
    "f4a7c2d": "train",
    "f5c8a3d": "dev",
    "f6d9b4e": "train",
    "f8c2e5b": "train",
    "h1b6e2f": "train",
    "h2d8a4c": "dev",
    "m1c9d5e": "dev",
    "p3c6e9a": "train",
    "p4d8f1c": "dev",
    "p6b3d8f": "dev",
    "q1c4e7f": "train",
    "q2b7e4c": "dev",
    "s6d9a3f": "train",
    "s7b3d6e": "dev",
    "s8e1f6a": "dev",
    "s9c2f7d": "dev",
    "t1a4c7e": "train",
    "t2d5e8a": "train",
    "t3e8b5a": "train",
    "t4f9c6b": "dev",
    "t5a2c7e": "dev",
    "v1e6c3a": "dev",
    "v2f7a2d": "train",
}
# cf6abd2 is an official-generator smoke/reference family.  Its task ids can
# collide with official dataset ids, so it lives in tasks_reference/, not here.
REFERENCE_FAMILIES = {"cf6abd2"}


def main() -> None:
    official_train_dev = set()
    for name in ("train.txt", "dev.txt"):
        path = ROOT / "data" / "datasets" / name
        if path.exists():
            official_train_dev |= {line.strip() for line in path.read_text().splitlines() if line.strip()}

    rows = []
    family_to_tasks = defaultdict(list)
    instruction_hashes = defaultdict(list)
    unknown_families = set()
    for task_dir in sorted(TASKS.iterdir()):
        specs_path = task_dir / "specs.json"
        if not task_dir.is_dir() or not specs_path.exists():
            continue
        specs = json.loads(specs_path.read_text())
        generator_id = task_dir.name.rsplit("_", 1)[0]
        family_to_tasks[generator_id].append(task_dir.name)
        if generator_id not in FAMILY_SPLITS:
            unknown_families.add(generator_id)
            continue
        instruction = specs["instruction"]
        instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
        instruction_hashes[(generator_id, instruction_hash)].append(task_dir.name)
        rows.append(
            {
                "task_id": task_dir.name,
                "template_family": generator_id,
                "split": FAMILY_SPLITS[generator_id],
                "official_train_dev_id": task_dir.name in official_train_dev,
                "instruction_sha256": instruction_hash,
                "instruction": instruction,
            }
        )

    by_hash = defaultdict(list)
    for (family, digest), ids in instruction_hashes.items():
        by_hash[digest].append((family, ids))
    duplicate_instructions = {
        digest: values for digest, values in by_hash.items() if len(values) > 1
    }
    errors = []
    if unknown_families - REFERENCE_FAMILIES:
        errors.append(f"unmapped families: {sorted(unknown_families - REFERENCE_FAMILIES)}")
    if duplicate_instructions:
        errors.append(f"duplicate instructions: {duplicate_instructions}")
    official_overlap = [row["task_id"] for row in rows if row["official_train_dev_id"]]
    if official_overlap:
        errors.append(f"custom task ids overlap official train/dev: {official_overlap}")
    for family, task_ids in family_to_tasks.items():
        if family in FAMILY_SPLITS and len(task_ids) < 3:
            errors.append(f"family {family} has fewer than 3 instances: {task_ids}")

    metadata_path = BASE / "manifests" / "family_metadata.json"
    family_metadata = json.loads(metadata_path.read_text())["families"]
    payload = {
        "note": "Development-only family-level split; not an official benchmark split.",
        "family_metadata": str(metadata_path),
        "evaluation_roles": {
            family: entry["evaluation_role"]
            for family, entry in sorted(family_metadata.items())
        },
        "semantic_families": {
            family: entry["semantic_family"]
            for family, entry in sorted(family_metadata.items())
        },
        "final_eligible": {
            family: entry["final_eligible"]
            for family, entry in sorted(family_metadata.items())
        },
        "root": str(ROOT),
        "split_unit": "template_family",
        "family_splits": FAMILY_SPLITS,
        "family_task_counts": {family: len(ids) for family, ids in sorted(family_to_tasks.items())},
        "reference_families": sorted(REFERENCE_FAMILIES),
        "tasks": rows,
        "errors": errors,
        "warnings": (
            ["eval split has fewer than 30 tasks; do not treat it as a powered final evaluation."]
            if sum(1 for row in rows if row["split"] == "eval") < 30 else []
        ) + ["Official test lists/tasks are not read by this audit."],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    print(json.dumps({"family_task_counts": payload["family_task_counts"], "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
