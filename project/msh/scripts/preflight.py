"""Fail-fast preflight for a formal MSH round.

Every check here corresponds to a failure that already cost a run:

* reference solutions unreadable for the active root (B2 read the 0.1.3 root and
  produced 84 ``status=error`` repairs);
* a split that leaks test ids into training or acceptance;
* an empty / missing warm-start file (the round would silently train nothing);
* ``MSH_STUDENT`` left at ``api`` (the "student" would be DeepSeek while the
  trajectories still claim to be vLLM);
* a panel that is not a subset of train, or that was not produced by
  ``scripts/select_panel.py``.

Run it on the compute node before submitting the expensive stages.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmstart", default="", help="warm-start JSONL used by the round")
    ap.add_argument("--theta0", default="", help="theta0 adapter directory")
    ap.add_argument("--panel", default="", help="panel.json from scripts/select_panel.py")
    ap.add_argument("--out", default="preflight.json")
    ap.add_argument("--check-reference", action="store_true",
                    help="read every train/dev_val reference solution (needs AppWorld root)")
    ap.add_argument("--check-teacher", action="store_true", help="one tiny teacher call")
    a = ap.parse_args()

    from msh.sft_data import load_split_map
    from msh.splits import load_splits

    problems: list[str] = []
    notes: dict = {}

    root = os.environ.get("APPWORLD_ROOT")
    if not root:
        problems.append("APPWORLD_ROOT is not set; DATA_ROOT would fall back to the 0.1.3 root")
    elif not (Path(root) / "data" / "tasks").is_dir():
        problems.append(f"APPWORLD_ROOT={root} has no data/tasks directory")
    else:
        notes["appworld_root"] = root

    splits = load_splits()
    split_map = load_split_map()
    for name in ("train", "dev_val", "dev_sel"):
        if not splits.get(name):
            problems.append(f"split {name} is empty")
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for t in ids:
            if t in seen:
                problems.append(f"task {t} appears in both {seen[t]} and {name}")
            seen[t] = name
    for frozen in ("test_normal", "test_challenge"):
        for other in ("train", "dev_val", "dev_sel"):
            overlap = set(splits.get(frozen, [])) & set(splits.get(other, []))
            if overlap:
                problems.append(f"{len(overlap)} frozen {frozen} ids appear in {other}")
    notes["n_train"] = len(splits.get("train", []))
    notes["n_dev_val"] = len(splits.get("dev_val", []))
    notes["n_dev_sel"] = len(splits.get("dev_sel", []))
    if len(split_map) != sum(len(v) for v in splits.values()):
        notes["split_map_warning"] = "load_split_map does not cover every manifest split"

    if os.environ.get("MSH_STUDENT", "api").lower() != "vllm":
        problems.append("MSH_STUDENT is not 'vllm'; the student would be the API model")

    if a.warmstart:
        p = Path(a.warmstart)
        if not p.is_file():
            problems.append(f"warm-start file missing: {p}")
        else:
            n = sum(1 for line in open(p) if line.strip())
            notes["warmstart_records"] = n
            if n == 0:
                problems.append("warm-start file is empty")

    if a.theta0 and not Path(a.theta0).exists():
        problems.append(f"theta0 adapter missing: {a.theta0}")

    if a.panel:
        panel = json.loads(Path(a.panel).read_text())
        ids = panel.get("task_ids", [])
        notes["panel_size"] = len(ids)
        if len(set(ids)) != len(ids):
            problems.append("panel contains duplicate ids")
        bad = [t for t in ids if split_map.get(t) != "train"]
        if bad:
            problems.append(f"{len(bad)} panel ids are not in the train split (e.g. {bad[:3]})")
        if "seed" not in panel or "strata" not in panel:
            problems.append("panel was not produced by scripts/select_panel.py")

    if a.check_reference:
        from msh.infopolicy import reference_solution
        missing, empty = [], []
        for split in ("train", "dev_val"):
            for t in splits.get(split, []):
                try:
                    code = reference_solution(t)
                except Exception as e:
                    missing.append(f"{t}: {type(e).__name__}")
                    continue
                if not code.strip():
                    empty.append(t)
        notes["reference_missing"] = missing[:10]
        notes["reference_empty"] = empty[:10]
        if missing:
            problems.append(f"{len(missing)} reference solutions unreadable")
        if empty:
            problems.append(f"{len(empty)} reference solutions empty")

    if a.check_teacher:
        try:
            from msh.llm import ChatModel
            from msh.config import TEACHER_MODEL
            cm = ChatModel(model=TEACHER_MODEL)
            cm.chat([{"role": "user", "content": "reply with OK"}], max_tokens=16)
            notes["teacher"] = "reachable"
        except Exception as e:
            problems.append(f"teacher unreachable: {e!r}"[:300])

    result = {"ok": not problems, "problems": problems, "notes": notes}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result, ensure_ascii=False))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
