#!/usr/bin/env python3
"""Summarize 30 families x 3 instances x 2 rollout seeds (+ teacher)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
META = BASE / "manifests" / "family_metadata.json"


def load(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def summarize(rows: list[dict], families: dict) -> dict:
    by_family = defaultdict(list)
    by_difficulty = Counter()
    success_by_difficulty = Counter()
    for row in rows:
        family = row["template_family"]
        by_family[family].append(row)
        difficulty = families[family]["difficulty_label"]
        by_difficulty[difficulty] += 1
        success_by_difficulty[difficulty] += int(bool(row["success"]))
    return {
        "n": len(rows),
        "success": sum(int(bool(row["success"])) for row in rows),
        "by_difficulty": dict(by_difficulty),
        "success_by_difficulty": dict(success_by_difficulty),
        "by_family": {
            family: {
                "n": len(items),
                "success": sum(int(bool(item["success"])) for item in items),
                "mean_steps": round(sum(item["steps"] for item in items) / len(items), 2),
                "seeds": sorted({item.get("seed") for item in items}),
                "stop_reasons": dict(Counter(item["stop_reason"] for item in items)),
            }
            for family, items in sorted(by_family.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dirs", required=True,
                        help="comma-separated result directories (one per seed)")
    parser.add_argument("--teacher-dir", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    families = json.loads(META.read_text())["families"]
    student_rows = []
    for directory in args.student_dirs.split(","):
        if directory.strip():
            student_rows.extend(load(BASE / directory))
    payload = {"student": summarize(student_rows, families)}
    if args.teacher_dir:
        payload["teacher"] = summarize(load(BASE / args.teacher_dir), families)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: {k: value[k] for k in ("n", "success", "by_difficulty", "success_by_difficulty")}
                      for key, value in payload.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
