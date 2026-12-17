#!/usr/bin/env python3
"""Aggregate the 9-family student/teacher calibration smoke."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MANIFEST = BASE / "manifests" / "b2_task_manifest.json"
META = BASE / "manifests" / "family_metadata.json"
STUDENT = BASE / "runs" / "ext9_calib_student_qwen4b"
TEACHER = BASE / "runs" / "ext9_calib_teacher_deepseek"
OUT = BASE / "runs" / "ext9_calibration_summary.json"


def load_dir(directory: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        rows[data["task_id"]] = data
    return rows


def summarize(rows: dict[str, dict], family_meta: dict[str, dict]) -> dict:
    by_difficulty = Counter()
    success_by_difficulty = Counter()
    for _, row in rows.items():
        family = row["template_family"]
        difficulty = family_meta[family]["difficulty_label"]
        by_difficulty[difficulty] += 1
        success_by_difficulty[difficulty] += int(bool(row.get("success")))
    return {
        "n": len(rows),
        "success": sum(int(bool(row.get("success"))) for row in rows.values()),
        "by_difficulty": dict(by_difficulty),
        "success_by_difficulty": dict(success_by_difficulty),
        "stop_reasons": dict(Counter(row.get("stop_reason", "unknown") for row in rows.values())),
        "mean_steps": round(
            sum(row.get("steps", 0) for row in rows.values()) / max(1, len(rows)), 2
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", default=str(STUDENT))
    parser.add_argument("--teacher", default=str(TEACHER))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    meta = json.loads(META.read_text())["families"]
    task_family = {
        row["task_id"]: row["template_family"]
        for row in manifest["tasks"]
        if row.get("validation_passed")
    }
    student = load_dir(Path(args.student))
    teacher = load_dir(Path(args.teacher))
    rows = []
    for family in sorted(meta):
        s_rows = [row for row in student.values() if row["template_family"] == family]
        t_rows = [row for row in teacher.values() if row["template_family"] == family]
        rows.append(
            {
                "family": family,
                "difficulty": meta[family]["difficulty_label"],
                "semantic_family": meta[family]["semantic_family"],
                "student_n": len(s_rows),
                "student_success": sum(int(bool(row.get("success"))) for row in s_rows),
                "student_steps": round(
                    sum(row.get("steps", 0) for row in s_rows) / max(1, len(s_rows)), 2
                ),
                "student_stop": dict(Counter(row.get("stop_reason") for row in s_rows)),
                "teacher_n": len(t_rows),
                "teacher_success": sum(int(bool(row.get("success"))) for row in t_rows),
                "teacher_steps": round(
                    sum(row.get("steps", 0) for row in t_rows) / max(1, len(t_rows)), 2
                ),
                "teacher_stop": dict(Counter(row.get("stop_reason") for row in t_rows)),
            }
        )
    payload = {
        "note": "Small-scale calibration smoke; task counts per family are reported; not a powered benchmark result.",
        "student": summarize(student, meta),
        "teacher": summarize(teacher, meta),
        "paired": rows,
        "student_task_families_seen": {
            task_family.get(row.get("task_id")): row.get("task_id") for row in student.values()
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"student": payload["student"], "teacher": payload["teacher"]}, indent=2))
    for row in rows:
        print(
            f"{row['family']} {row['difficulty']:6s} "
            f"student={row['student_success']}/{row['student_n']} steps={row['student_steps']} "
            f"teacher={row['teacher_success']}/{row['teacher_n']} steps={row['teacher_steps']}"
        )


if __name__ == "__main__":
    main()
