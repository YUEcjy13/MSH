"""Information policy for the teaching harness (v0.3.1 §4.3, plan_P0 T6).

Allowed to the teacher:
  * the task instruction and supervisor profile (student-visible anyway),
  * the student's own trajectory (code + outputs),
  * the public API docs,
  * the reference solution of train and dev_val tasks (privileged; levels L3/L4 and the
    locator). dev_val only serves the teaching harness (S_val, v0.3.1 §12.3 option A);
    model and deployment-harness acceptance use dev_sel, whose references stay closed.
Never shown to the teacher or the student:
  * evaluation.py / test_data.json (test assertions and their descriptions),
  * private_data.json, answer.json, DB contents not reachable through APIs,
  * any reference solution or data from dev_sel / test splits.

The audit side (this module) may read evaluation.py to *detect* leaks, but its
content is never placed in any prompt.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from msh.config import DATA_ROOT, PROJECT_ROOT

FORBIDDEN_FILES = ("evaluation.py", "test_data.json", "private_data.json", "answer.json", "generator.py")


def _gt_dir(task_id: str) -> Path:
    # Follow the 0.2.0/B2 root when set; DATA_ROOT remains the 0.1.3 default.
    root = Path(os.environ.get("APPWORLD_ROOT", str(DATA_ROOT)))
    return root / "data" / "tasks" / task_id / "ground_truth"


REFERENCE_SPLITS = ("train", "dev_val")


def _reference_ids() -> set[str]:
    from msh.splits import load_splits
    sp = load_splits()
    return {t for s in REFERENCE_SPLITS for t in sp[s]}


def reference_solution(task_id: str) -> str:
    """Reference solution code (train / dev_val only), canary line removed. Raises otherwise."""
    if task_id not in _reference_ids():
        raise PermissionError(f"reference solution requested for task {task_id} outside {REFERENCE_SPLITS}")
    gt = _gt_dir(task_id)

    def _read(name: str) -> str:
        try:
            code = (gt / name).read_text()
        except FileNotFoundError:
            return ""
        return "\n".join(l for l in code.splitlines() if "Canary String" not in l).strip()

    # Custom generators may emit no compiled code at all, or a file that only
    # holds the canary line; fall back to the public-API solution used during
    # generation/validation.  A missing compiled file must not turn the whole
    # state into status="error".
    code = _read("compiled_solution.py") or _read("solution.py")
    if not code:
        raise FileNotFoundError(f"no reference solution for {task_id} under {gt}")
    return code


# ---------------------------------------------------------------- leak audit
VALUE_PATTERNS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),  # emails
    re.compile(r"\b\d{3,}\b"),  # ids / amounts with >=3 digits
    re.compile(r"\b\d+\.\d+\b"),  # decimal amounts
    re.compile(r"'[^'\n]{3,}'|\"[^\"\n]{3,}\""),  # quoted literals
]


def _test_requirements(task_id: str) -> list[str]:
    src = (_gt_dir(task_id) / "evaluation.py").read_text()
    return re.findall(r'test\(\s*"""(.*?)"""', src, flags=re.DOTALL) + re.findall(r'test\(\s*"([^"]+)"', src)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


@dataclass
class LeakReport:
    ok: bool
    new_values: list[str]
    max_test_overlap: float
    reason: str = ""


def audit_help(task_id: str, help_text: str, visible_context: str, level: int, overlap_threshold: float = 0.6) -> LeakReport:
    """Reject help that (a) introduces concrete values absent from the student's context
    (levels 1-3; level 4 actions may compute values but still must not hardcode new ones),
    or (b) paraphrases a test assertion."""
    new_vals = []
    for pat in VALUE_PATTERNS:
        for v in pat.findall(help_text):
            v0 = v.strip("'\"")
            if v0 and v0 not in visible_context:
                new_vals.append(v0)
    overlap = 0.0
    ht = _tokens(help_text)
    for req in _test_requirements(task_id):
        rt = _tokens(req)
        if rt and ht:
            overlap = max(overlap, len(ht & rt) / len(ht | rt))
    if new_vals:
        return LeakReport(False, new_vals, overlap, "introduces values not visible to the student")
    if overlap >= overlap_threshold:
        return LeakReport(False, new_vals, overlap, "too similar to a test assertion")
    return LeakReport(True, new_vals, overlap)
