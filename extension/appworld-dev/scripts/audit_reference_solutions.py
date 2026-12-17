#!/usr/bin/env python3
"""Check that generated reference solutions use only public task APIs.

This is a static safety audit, not a substitute for executing the verifier.
Forbidden references are intentionally conservative: models, private data,
ground-truth files, and direct process/filesystem escape hatches.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
TASKS = ROOT / "data" / "tasks"
OUT = BASE / "manifests" / "reference_solution_audit.json"

FORBIDDEN = [
    "models.",
    "private_data",
    "ground_truth",
    "sqlite3",
    "subprocess",
    "open(",
    "shutil.",
    "os.system",
    "eval(",
]


def main() -> None:
    rows = []
    errors = []
    for task_dir in sorted(TASKS.iterdir()):
        solution_path = task_dir / "ground_truth" / "solution.py"
        required_apis_path = task_dir / "ground_truth" / "required_apis.json"
        if not solution_path.exists() or not required_apis_path.exists():
            continue
        text = solution_path.read_text()
        forbidden = [token for token in FORBIDDEN if token in text]
        called_apis = sorted(
            {
                f"{match.group(1)}.{match.group(2)}"
                for match in re.finditer(r"apis\.([a-z_]+)\.([a-z_]+)\(", text)
            }
        )
        required = set(json.loads(required_apis_path.read_text()))
        auth_helpers = {
            "simple_note.access_token_from",
            "file_system.access_token_from",
            "todoist.access_token_from",
            "splitwise.access_token_from",
            "phone.access_token_from",
            "venmo.access_token_from",
            "spotify.access_token_from",
            "phone.access_token_from",
        }
        undeclared = sorted(set(called_apis) - required - auth_helpers)
        if forbidden:
            errors.append(f"{task_dir.name}: forbidden references {forbidden}")
        if undeclared:
            errors.append(f"{task_dir.name}: APIs not in required_apis {undeclared}")
        rows.append(
            {
                "task_id": task_dir.name,
                "called_apis": called_apis,
                "forbidden_references": forbidden,
                "undeclared_apis": undeclared,
            }
        )
    payload = {
        "note": "Static public-API audit for generated reference solutions.",
        "tasks": rows,
        "errors": errors,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"tasks": len(rows), "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
