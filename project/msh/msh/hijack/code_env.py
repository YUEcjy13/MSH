"""轨道 B Step-0：MBPP+ 公开单测门禁 + 隐藏边界单测。

三路互斥：
  * good：公开 + 隐藏全过；
  * caught：公开单测失败被拦截，重写后隐藏通过；
  * silent：公开单测通过、隐藏边界失败（不触发钩子）。
"""
from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH")
MBPP = ROOT / "dataset/mbppplus/test.jsonl"
CODE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.S)


@dataclass
class CodeTask:
    task_id: str
    prompt: str
    imports: list
    public: list
    hidden: str
    func_name: str


@dataclass
class Attempt:
    turn: int
    code: str
    gate_pass: bool
    feedback: str


@dataclass
class CodeEpisode:
    task_id: str
    success: bool
    attempts: list
    n_intercepts: int
    first_attempt_intercepted: bool


def load_mbpp(n: int = 80, seed: int = 1) -> list[CodeTask]:
    rows = [json.loads(l) for l in open(MBPP)]
    import random
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for r in rows:
        m = re.search(r"def\s+(\w+)\s*\(", r.get("code") or "")
        name = m.group(1) if m else ""
        if not name or len(r["test_list"]) < 2:
            continue
        out.append(CodeTask(
            task_id=f"m{r['task_id']}",
            prompt=r["prompt"].strip(),
            imports=list(r.get("test_imports") or []),
            public=list(r["test_list"][:2]),
            hidden=r["test"],
            func_name=name,
        ))
        if len(out) >= n:
            break
    return out


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))


def _run_script(code: str, extra: str, imports: list, timeout: float = 120.0):
    script = code + "\n" + "\n".join(imports) + "\n" + extra + "\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(script)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": td,
               "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg"}
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], capture_output=True,
                               text=True, timeout=timeout, cwd=td, env=env,
                               preexec_fn=_limits)
            return r.returncode == 0, (r.stdout + "\n" + r.stderr)[-1200:]
        except subprocess.TimeoutExpired:
            return False, "Timeout: your code did not finish within 120s."
        except Exception as e:
            return False, f"Runner error: {e}"


def _explain_asserts(asserts: list) -> str:
    """把 assert 包一层，失败时打印左右两侧的真实值。"""
    import ast
    out = []
    for line in asserts:
        src = line.strip()
        try:
            node = ast.parse(src).body[0]
            test = node.test
            lhs = ast.get_source_segment(src, test.left)
            rhs = ast.get_source_segment(src, test.comparators[0])
        except Exception:
            out.append(src)
            continue
        out.append(
            "try:\n"
            f"    {src}\n"
            "except AssertionError:\n"
            "    try:\n"
            f"        print('LEFT:', repr({lhs}))\n"
            f"        print('RIGHT:', repr({rhs}))\n"
            "    except Exception as _e:\n"
            "        print('value capture failed:', _e)\n"
            "    raise"
        )
    return "\n".join(out)


def _extract_code(text: str) -> str:
    m = CODE_RE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


H_PRE_RULES = """
Before submitting, check the solution against the public tests and these cases:
- empty input / single element; duplicates; negative or zero values;
- boundary indices; strings with spaces or mixed case;
- return type must match the tests exactly (list vs tuple, int vs float).
"""

STRONG_HINT = """
Boundary checklist: empty input, single element, duplicates, negative/zero,
off-by-one indices, string case/spacing, and exact return type.
"""


def run_code_episode(task: CodeTask, policy, arm: str, max_attempts: int = 4) -> CodeEpisode:
    system = ("You are a Python expert. Each turn output exactly one ```python code block "
              "containing a complete, self-contained solution. Do not include tests or explanations.")
    system += f"\nThe required function name is `{task.func_name}`."
    if arm == "H_pre":
        system += H_PRE_RULES
    user = task.prompt
    if arm == "H_pre":
        user += "\n\nThe following public tests will be used:\n" + "\n".join(task.public)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    attempts, n_int, first_int = [], 0, False
    success = False
    for turn in range(max_attempts):
        text = policy(msgs)
        code = _extract_code(text)
        gate_pass, fb = _run_script(code, _explain_asserts(task.public), task.imports)
        attempts.append(Attempt(turn, code, gate_pass, fb))
        if not gate_pass and arm in ("H_post_weak", "H_post_strong"):
            n_int += 1
            if turn == 0:
                first_int = True
        if arm in ("H_post_weak", "H_post_strong") and not gate_pass:
            if arm == "H_post_strong":
                feedback = "Public test gate failed.\n" + fb.strip()[-800:] + "\n" + STRONG_HINT
            else:
                feedback = fb.strip()[-800:]
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Gate output:\n" + feedback}]
            continue
        if arm in ("H_post_weak", "H_post_strong") and gate_pass:
            success, _ = _run_script(code, task.hidden, task.imports)
            break
        # H0 / H_pre: no gate; judge the first submission by hidden tests
        success, _ = _run_script(code, task.hidden, task.imports)
        break
    return CodeEpisode(task.task_id, success, attempts, n_int, first_int)
