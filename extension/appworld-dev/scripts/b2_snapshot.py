#!/usr/bin/env python3
"""Freeze a reproducible snapshot and exposure ledger for the B2 pool.

Writes two manifests:
  manifests/b2_snapshot.json        -- versions, hashes, counts
  manifests/b2_exposure_ledger.json -- which role/exposure each family has had

The ledger is deliberately conservative: calibration smoke is recorded as
exposure; no family has been used for formal training/selection yet.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
MANIFESTS = BASE / "manifests"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _git_head(cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd or BASE), text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _pkg(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def main() -> None:
    split = json.loads((MANIFESTS / "b2_split_manifest.json").read_text())
    task_manifest = json.loads((MANIFESTS / "b2_task_manifest.json").read_text())
    metadata = json.loads((MANIFESTS / "family_metadata.json").read_text())["families"]
    diversity = json.loads((MANIFESTS / "b2_diversity_audit.json").read_text())
    roles = split["evaluation_roles"]
    difficulty = Counter()
    role_counts = Counter()
    for family, count in split["family_task_counts"].items():
        difficulty[metadata[family]["difficulty_label"]] += count
        role_counts[roles[family]] += count

    task_digests = {}
    for specs_path in sorted(TASKS.glob("*/specs.json")):
        task_id = specs_path.parent.name
        if task_id.rsplit("_", 1)[0] not in roles:
            continue
        evaluation = specs_path.parent / "ground_truth" / "evaluation.py"
        task_digests[task_id] = {
            "specs": _sha(specs_path),
            "evaluation": _sha(evaluation) if evaluation.exists() else None,
        }

    snapshot = {
        "pool": "appworld-0.2.0-dev-b2",
        "appworld_repo_head": _git_head(BASE / "repo"),
        "msh_repo_head": _git_head(BASE.parents[1]),
        "appworld_version": _pkg("appworld"),
        "python": sys.version.split()[0],
        "root": str(ROOT),
        "n_tasks": len(task_manifest["tasks"]),
        "n_families": len(roles),
        "family_task_counts": split["family_task_counts"],
        "split_task_counts": dict(Counter(row["split"] for row in split["tasks"])),
        "role_task_counts": dict(role_counts),
        "difficulty_task_counts": dict(difficulty),
        "input_hashes": {
            "b2_task_manifest.json": _sha(MANIFESTS / "b2_task_manifest.json"),
            "b2_split_manifest.json": _sha(MANIFESTS / "b2_split_manifest.json"),
            "family_metadata.json": _sha(MANIFESTS / "family_metadata.json"),
        },
        "task_digests": task_digests,
        "diversity": {
            "instruction_unique": diversity["instruction_unique"],
            "instruction_unique_ratio": diversity["instruction_unique_ratio"],
            "initial_state_unique": diversity["initial_state_unique"],
            "initial_state_unique_ratio": diversity["initial_state_unique_ratio"],
        },
        "note": ("Snapshot for version disambiguation. Formal runs must record "
                 "this file's hash alongside model/adapter and harness versions."),
    }
    (MANIFESTS / "b2_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")

    ledger = {
        "note": ("Exposure ledger. 'calibration_smoke' means the family was run "
                 "once (or a few times) for data-quality calibration; it is not "
                 "formal training/selection evidence. No family is final_eligible."),
        "formal_experiments_started": False,
        "families": {},
    }
    by_family = defaultdict(list)
    for row in task_manifest["tasks"]:
        by_family[row["template_family"]].append(row["task_id"])
    for family in sorted(roles):
        ledger["families"][family] = {
            "role": roles[family],
            "split": split["family_splits"][family],
            "difficulty": metadata[family]["difficulty_label"],
            "capability_primary": metadata[family].get("capability_primary"),
            "semantic_family": metadata[family]["semantic_family"],
            "n_tasks": len(by_family[family]),
            "exposures": ["calibration_smoke"],
            "used_for_training": False,
            "used_for_selection": False,
            "final_eligible": False,
        }
    (MANIFESTS / "b2_exposure_ledger.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({k: snapshot[k] for k in (
        "appworld_repo_head", "msh_repo_head", "appworld_version", "n_tasks", "n_families",
        "split_task_counts", "role_task_counts", "difficulty_task_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
