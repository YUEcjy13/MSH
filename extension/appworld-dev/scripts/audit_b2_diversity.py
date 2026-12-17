#!/usr/bin/env python3
"""Diversity and leakage audit for the B2 extension task pool.

Checks three properties that a task count alone does not capture:

1. instruction uniqueness (overall and per template family);
2. initial database state uniqueness (a hash of every task's ``dbs/`` files);
3. reference-solution API similarity across families.  High-overlap families
   must live in the same split, unless they are explicitly marked as a
   transfer pair in ``family_metadata.json``.

The audit is deliberately conservative: it raises errors only for concrete
leaks (duplicate initial states, high API overlap across splits) and reports
lower instruction diversity as a warning so it can be reviewed.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
SPLIT = BASE / "manifests" / "b2_split_manifest.json"
META = BASE / "manifests" / "family_metadata.json"
OUT = BASE / "manifests" / "b2_diversity_audit.json"

MIN_INSTRUCTION_UNIQUE = 0.80
API_OVERLAP_THRESHOLD = 0.90


def _state_hash(task_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((task_dir / "dbs").glob("*")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _apis(task_dir: Path) -> set[str]:
    path = task_dir / "ground_truth" / "required_apis.json"
    if not path.exists():
        return set()
    raw = json.loads(path.read_text())
    # Login/bootstrap calls are identical for every task and would inflate
    # similarity; compare the task-specific operations only.
    return {api for api in raw if not api.startswith("supervisor.") and not api.endswith(".login")}


def main() -> None:
    split = json.loads(SPLIT.read_text())
    metadata = json.loads(META.read_text())["families"]
    family_splits = split["family_splits"]

    instructions: dict[str, str] = {}
    family_instructions: dict[str, set[str]] = defaultdict(set)
    family_apis: dict[str, set[str]] = defaultdict(set)
    state_hashes: dict[str, list[str]] = defaultdict(list)

    for specs_path in sorted(TASKS.glob("*/specs.json")):
        task_id = specs_path.parent.name
        family = task_id.rsplit("_", 1)[0]
        if family not in family_splits:
            continue
        instruction = json.loads(specs_path.read_text())["instruction"]
        instructions[task_id] = instruction
        family_instructions[family].add(instruction)
        family_apis[family] |= _apis(specs_path.parent)
        state_hashes[_state_hash(specs_path.parent)].append(task_id)

    n_tasks = len(instructions)
    unique_instructions = len(set(instructions.values()))
    duplicate_states = {digest: ids for digest, ids in state_hashes.items() if len(ids) > 1}

    api_pairs = []
    for a, b in itertools.combinations(sorted(family_apis), 2):
        union = family_apis[a] | family_apis[b]
        jaccard = len(family_apis[a] & family_apis[b]) / len(union) if union else 0.0
        if jaccard >= API_OVERLAP_THRESHOLD:
            same_split = family_splits.get(a) == family_splits.get(b)
            transfer_pair = (
                metadata.get(a, {}).get("semantic_family")
                == metadata.get(b, {}).get("semantic_family")
                and (metadata.get(a, {}).get("transfer_ok")
                     or metadata.get(b, {}).get("transfer_ok"))
            )
            api_pairs.append({
                "a": a, "b": b, "jaccard": round(jaccard, 4),
                "same_split": same_split, "transfer_pair": transfer_pair,
                "shared_apis": sorted(family_apis[a] & family_apis[b]),
            })

    errors = []
    warnings = []
    if duplicate_states:
        errors.append("duplicate initial states: " + json.dumps(duplicate_states)[:1000])
    if n_tasks and unique_instructions / n_tasks < MIN_INSTRUCTION_UNIQUE:
        warnings.append(
            f"instruction unique ratio {unique_instructions}/{n_tasks} "
            f"< {MIN_INSTRUCTION_UNIQUE:.2f}"
        )
    for pair in api_pairs:
        if not pair["same_split"] and not pair["transfer_pair"]:
            errors.append(
                f"API overlap {pair['a']}<->{pair['b']} Jaccard={pair['jaccard']} "
                "spans splits without a transfer marker"
            )
    low_families = {
        family: len(values) for family, values in sorted(family_instructions.items())
        if len(values) < 3
    }
    if low_families:
        warnings.append(f"families with <3 unique instructions: {low_families}")

    payload = {
        "n_tasks": n_tasks,
        "n_families": len(family_instructions),
        "instruction_unique": unique_instructions,
        "instruction_unique_ratio": round(unique_instructions / n_tasks, 4) if n_tasks else 0.0,
        "initial_state_unique": len(state_hashes),
        "initial_state_unique_ratio": round(len(state_hashes) / n_tasks, 4) if n_tasks else 0.0,
        "duplicate_initial_states": duplicate_states,
        "api_overlap_pairs": sorted(api_pairs, key=lambda x: -x["jaccard"]),
        "errors": errors,
        "warnings": warnings,
        "note": ("Development-only quality audit. API overlap is computed from "
                 "ground_truth/required_apis.json after removing login and "
                 "supervisor bootstrap calls."),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
