#!/usr/bin/env python3
"""Audit semantic-family isolation, difficulty rubric, and final-eligibility.

Run from the B-line repo:
  APPWORLD_ROOT=$BASE/root PYTHONPATH=. $BASE/env/bin/python \
      $BASE/scripts/audit_semantic_families.py
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from generate.tasks.task_generators import BaseTaskGenerator

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
METADATA = BASE / "manifests" / "family_metadata.json"
SPLIT = BASE / "manifests" / "b2_split_manifest.json"
OUT = BASE / "manifests" / "semantic_family_audit.json"

CUSTOM_IDS = {
    "9a1c4e2",
    "7b2d9f1",
    "4c8e2a7",
    "5e3a9d2",
    "e1a7c3d",
    "e2f4b8a",
    "m1c9d5e",
    "h1b6e2f",
    "h2d8a4c",
    "t1a4c7e",
    "f3b7d2a",
    "p3c6e9a",
    "p4d8f1c",
    "f8c2e5b",
    "s6d9a3f",
    "t2d5e8a",
    "f4a7c2d",
    "s7b3d6e",
    "q1c4e7f",
    "v1e6c3a",
    "f5c8a3d",
    "f6d9b4e",
    "s8e1f6a",
    "q2b7e4c",
    "v2f7a2d",
    "s9c2f7d",
    "t3e8b5a",
    "t4f9c6b",
    "t5a2c7e",
    "p6b3d8f",
}


def main() -> None:
    metadata = json.loads(METADATA.read_text())
    split = json.loads(SPLIT.read_text())
    family_splits = split["family_splits"]
    family_counts = split["family_task_counts"]
    errors: list[str] = []
    warnings: list[str] = []
    rows = {}

    bands = metadata["bands"]
    dimensions = metadata["difficulty_dimensions"]
    for family_id, entry in sorted(metadata["families"].items()):
        issues: list[str] = []
        scores = entry["scores"]
        if len(scores) != len(dimensions):
            issues.append(f"score length {len(scores)} != {len(dimensions)}")
        if any(score < 0 or score > 2 for score in scores):
            issues.append("scores must be in [0, 2]")
        total = sum(scores)
        label = entry["difficulty_label"]
        low, high = bands[label]
        if not low <= total <= high:
            issues.append(f"score total {total} is outside band {label} [{low}, {high}]")
        expected_split = {
            "ext_train": "train",
            "ext_dev_val": "dev",
            "ext_dev_sel": "dev",
            "pilot_eval": "eval",
            "pilot_transfer_eval": "eval",
        }.get(entry["evaluation_role"])
        if expected_split is None:
            issues.append(f"unknown evaluation_role: {entry['evaluation_role']}")
        elif family_splits.get(family_id) != expected_split:
            issues.append(
                f"role {entry['evaluation_role']} expects split {expected_split}, "
                f"found {family_splits.get(family_id)}"
            )
        if entry["final_eligible"]:
            issues.append("pilot families must not be final-eligible")
        if family_counts.get(family_id, 0) < 3:
            issues.append(f"family has fewer than 3 tasks: {family_counts.get(family_id, 0)}")
        if family_id not in family_splits:
            issues.append("family missing from split manifest")
        rows[family_id] = {
            "semantic_family": entry["semantic_family"],
            "evaluation_role": entry["evaluation_role"],
            "difficulty_label": label,
            "score_total": total,
            "split": family_splits.get(family_id),
            "task_count": family_counts.get(family_id, 0),
            "issues": issues,
        }
        errors.extend(f"{family_id}: {issue}" for issue in issues)

    # Semantic-family isolation: related families cannot be train vs eval unless
    # the eval family is explicitly marked as a transfer/calibration family.
    semantic_to_rows = defaultdict(list)
    for family_id, entry in metadata["families"].items():
        semantic_to_rows[entry["semantic_family"]].append(
            (family_id, family_splits.get(family_id), entry["transfer_ok"])
        )
    for semantic_family, values in sorted(semantic_to_rows.items()):
        splits = {split_name for _, split_name, _ in values}
        if len(splits) > 1:
            allowed = any(transfer for _, _, transfer in values)
            message = f"{semantic_family}: related families span splits {sorted(splits)}"
            if allowed:
                warnings.append(message + " (explicit transfer family)")
            else:
                errors.append(message + " without transfer_ok")

    # Correct the official-family count: 13 public YAML files are application
    # combinations, while the registered code has many more generator classes.
    official_rows = [
        (gid, tuple(klass.required_apps))
        for gid, klass in BaseTaskGenerator.iter_registered()
        if gid not in CUSTOM_IDS
    ]
    official_combos = Counter(apps for _, apps in official_rows)
    official_coverage = {
        "registered_official_classes": len(official_rows),
        "official_app_combinations": len(official_combos),
        "yaml_application_files": len(list((BASE / "repo" / "generate" / "tasks" / "task_generators").glob("*.yaml"))),
        "note": "The 13 public YAML files are application-combination files, not 13 generator classes.",
    }

    payload = {
        "metadata": str(METADATA),
        "split_manifest": str(SPLIT),
        "difficulty_dimensions": dimensions,
        "bands": bands,
        "families": rows,
        "official_coverage": official_coverage,
        "warnings": warnings,
        "errors": errors,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"families": len(rows), "warnings": warnings, "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
