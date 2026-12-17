#!/usr/bin/env python3
"""Audit custom B2 generators against local YAML metadata and generated tasks."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import yaml

from generate.tasks.task_generators import BaseTaskGenerator

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
CONFIG = BASE / "configs" / "custom_generators.yaml"
TASK_MANIFEST = BASE / "manifests" / "b2_task_manifest.json"
SPLIT_MANIFEST = BASE / "manifests" / "b2_split_manifest.json"
OUT = BASE / "manifests" / "custom_generator_audit.json"

NEGATIVE_LOGS = {
    "9a1c4e2": "logs/negative_verifier_full_db.log",
    "7b2d9f1": "logs/negative_verifier_cross_app_final.log",
    "4c8e2a7": "logs/negative_verifier_quote_archive.log",
    "5e3a9d2": "logs/negative_verifier_note_archive_final3.log",
    "e1a7c3d": "logs/negative_verifier_todoist_rename.log",
    "e2f4b8a": "logs/negative_verifier_file_inbox.log",
    "m1c9d5e": "logs/negative_verifier_todoist_focus.log",
    "h1b6e2f": "logs/negative_verifier_todoist_export.log",
    "h2d8a4c": "logs/negative_verifier_splitwise_settle.log",
    "t1a4c7e": "logs/negative_verifier_todoist_overdue.log",
    "f3b7d2a": "logs/negative_verifier_file_dated_archive.log",
    "p3c6e9a": "logs/negative_verifier_phone_alarm_conflict.log",
    "p4d8f1c": "logs/negative_verifier_phone_contact_merge.log",
    "f8c2e5b": "logs/negative_verifier_file_recovery.log",
    "s6d9a3f": "logs/negative_verifier_splitwise_refund.log",
    "t2d5e8a": "logs/negative_verifier_todoist_triage.log",
    "f4a7c2d": "logs/negative_verifier_file_dedupe.log",
    "s7b3d6e": "logs/negative_verifier_splitwise_payment_dedupe.log",
    "q1c4e7f": "logs/negative_verifier_spotify_merge.log",
    "v1e6c3a": "logs/negative_verifier_venmo_request_deny.log",
    "f5c8a3d": "logs/negative_verifier_file_csv_split.log",
    "f6d9b4e": "logs/negative_verifier_file_manifest_rename.log",
    "s8e1f6a": "logs/negative_verifier_splitwise_expense_correct.log",
    "q2b7e4c": "logs/negative_verifier_spotify_artist_cleanup.log",
    "v2f7a2d": "logs/negative_verifier_venmo_request_approve.log",
    "s9c2f7d": "logs/negative_verifier_splitwise_expense_dedupe.log",
    "t3e8b5a": "logs/negative_verifier_todoist_multiproject_overdue.log",
    "t4f9c6b": "logs/negative_verifier_todoist_comment.log",
    "p6b3d8f": "logs/negative_verifier_phone_alarm_delete.log",
    "t5a2c7e": "logs/negative_verifier_todoist_complete_label.log",
}


def normalize(text: str) -> str:
    return " ".join(text.split())


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())["generators"]
    task_manifest = json.loads(TASK_MANIFEST.read_text())
    split_manifest = json.loads(SPLIT_MANIFEST.read_text())
    family_splits = split_manifest["family_splits"]
    tasks_by_family = Counter(
        task["template_family"] for task in task_manifest["tasks"]
    )
    errors: list[str] = []
    report = {}
    for generator_id, entry in config.items():
        issues: list[str] = []
        source = BASE / entry["source"]
        if not source.exists():
            issues.append(f"missing source: {source}")
        try:
            klass = BaseTaskGenerator.by_id(generator_id)
        except Exception as error:
            issues.append(f"not registered: {type(error).__name__}: {error}")
            report[generator_id] = {"issues": issues}
            errors.extend(f"{generator_id}: {issue}" for issue in issues)
            continue
        if klass.id() != generator_id:
            issues.append(f"id mismatch: {klass.id()}")
        if list(klass.required_apps) != list(entry["required_apps"]):
            issues.append(f"required_apps mismatch: {klass.required_apps}")
        if list(klass.allowed_apps) != list(entry["allowed_apps"]):
            issues.append(f"allowed_apps mismatch: {klass.allowed_apps}")
        if normalize(klass.__doc__ or "") != normalize(entry["instruction_template"]):
            issues.append("class docstring != YAML instruction_template")
        generator = klass()
        code_checks = {}
        for check_name in entry["official_code_checks"]:
            try:
                getattr(generator, check_name)()
                code_checks[check_name] = "pass"
            except Exception as error:
                code_checks[check_name] = f"fail: {type(error).__name__}: {error}"
                issues.append(f"{check_name}: {code_checks[check_name]}")
        count = tasks_by_family[generator_id]
        if count != entry["task_count_expected"]:
            issues.append(f"task count {count} != {entry['task_count_expected']}")
        if family_splits.get(generator_id) != entry["family_split"]:
            issues.append(
                f"split mismatch: manifest={family_splits.get(generator_id)} "
                f"yaml={entry['family_split']}"
            )
        family_tasks = [
            task for task in task_manifest["tasks"] if task["template_family"] == generator_id
        ]
        for task in family_tasks:
            if not task.get("validation_passed"):
                issues.append(f"{task['task_id']} validation_passed is false")
            if not task.get("num_tests"):
                issues.append(f"{task['task_id']} has no test_data")
        log_path = BASE / NEGATIVE_LOGS[generator_id]
        log_text = log_path.read_text() if log_path.exists() else ""
        if "ALL" not in log_text or "REJECTED" not in log_text:
            issues.append(f"negative log not clean: {log_path}")
        if "alternative_valid: success=True" not in log_text:
            issues.append(f"valid alternative not accepted: {log_path}")
        report[generator_id] = {
            "source": str(source),
            "family_split": family_splits.get(generator_id),
            "task_count": count,
            "code_checks": code_checks,
            "negative_log": str(log_path),
            "issues": issues,
        }
        errors.extend(f"{generator_id}: {issue}" for issue in issues)

    payload = {
        "note": "Custom development-only generators; not official AppWorld YAML schema.",
        "config": str(CONFIG),
        "generators": report,
        "errors": errors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    print(json.dumps({"generators": list(report), "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
