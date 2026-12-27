"""MATH-Python environment with a reactive diagnostic harness (H_post)."""
from __future__ import annotations
import json, re, subprocess, sys, tempfile, os
from dataclasses import dataclass, field

SYS0 = ("You are a math solver. Solve the problem by writing one ```python code block. "
        "The program must compute the answer and print it on the last line.")
SYSPRE = (SYS0 + " Import every library you use (e.g. sympy) and make sure the final "
          "answer is printed as a bare expression.")

def load_math(path: str, levels=(3,4,5), n: int = 0):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if int(r.get("level", 0)) in levels]
    return rows[:n] if n else rows

def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    return (m.group(1) if m else (text or "")).strip()

def run_code(code: str, timeout: float = 8.0):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "soln.py")
        open(p, "w").write(code)
        try:
            r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout, cwd=d)
            return r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            return 124, "", "TIMEOUT"

_LAST = re.compile(r"[-+]?\d*\.?\d+(?:/\d+)?|[A-Za-z]+\^?-?\d+")

def answer_from_stdout(out: str):
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    return lines[-1] if lines else None

def match(pred, gold: str) -> bool:
    if pred is None: return False
    import sympy as sp
    def parse(s):
        s = str(s).strip().strip("$").replace("\\left", "").replace("\\right", "")
        s = s.replace("\\,", "").replace(" ", "")
        try: return sp.sympify(s)
        except Exception: return None
    a, b = parse(pred), parse(gold)
    if a is not None and b is not None:
        try:
            if sp.simplify(a - b) == 0: return True
        except Exception: pass
    return str(pred).strip().strip("$") == str(gold).strip().strip("$")

@dataclass
class MTurn:
    turn: int; code: str; hooked: bool; output: str; error: str

@dataclass
class MEpisode:
    task_id: str; success: bool; turns: list; n_intercepts: int

def diagnose(code: str, rc: int, out: str, err: str, q: float, task_id: str, turn: int, seed: int):
    """Return (should_intercept, hint).  Intercept only on correctable failures."""
    if rc == 0 and out.strip():
        return False, ""
    if "SyntaxError" in err or "IndentationError" in err:
        return True, "Your code did not run because of a syntax error. Fix the syntax and print the final answer."
    if rc == 0 and not out.strip():
        return True, "Your code ran but printed nothing. Print the final answer on the last line."
    if "NameError" in err:
        m = re.search(r"name '(\w+)' is not defined", err)
        name = m.group(1) if m else "a library"
        return True, f"Your code raised NameError for {name}. Import the needed library (e.g. `import sympy as sp` or `import math`) before using it."
    if "ModuleNotFoundError" in err:
        return True, "Your code imported a module that is unavailable. Use only the standard library or sympy."
    if rc == 124 or "TIMEOUT" in err:
        return True, "Your code timed out. Simplify the computation and print the answer."
    return True, "Your code raised an error. Read the traceback, fix the cause, and print the final answer."

def run_math_episode(rec: dict, policy, harness: str, q: float = 1.0,
                      max_turns: int = 4, seed: int = 0) -> MEpisode:
    system = SYS0 if harness != "H_pre" else SYSPRE
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": rec["problem"] + "\n\nWhen done, end with the answer printed by the program."}]
    n_int = 0; turns = []
    for t in range(max_turns):
        text = policy(msgs)
        code = extract_code(text)
        rc, out, err = run_code(code)
        pred = answer_from_stdout(out) if rc == 0 else None
        ok = match(pred, rec["answer"]) if pred is not None else False
        hooked = False; hint = ""
        if harness == "H_post" and not ok:
            should, hint = diagnose(code, rc, out, err, q, rec["unique_id"], t, seed)
            import hashlib
            hit = q >= 1 or (q > 0 and int(hashlib.sha256(f"{rec['unique_id']}|{t}|{seed}".encode()).hexdigest()[:8],16)/0xFFFFFFFF < q)
            if should and hit:
                hooked = True; n_int += 1
                obs = "[Harness check] " + hint
                turns.append(MTurn(t, code, True, obs, err[-400:]))
                if t == max_turns - 1: break
                msgs = msgs + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                               {"role": "user", "content": "Output:\n```\n" + obs + "\n```"}]
                continue
        turns.append(MTurn(t, code, False, out[-500:], err[-400:]))
        if ok:
            return MEpisode(rec["unique_id"], True, turns, n_int)
        obs = out if rc == 0 else (err[-500:] or out[-500:])
        msgs = msgs + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                       {"role": "user", "content": "Output:\n```\n" + obs + "\n```"}]
    success = match(answer_from_stdout(turns[-1].output) if turns else None, rec["answer"])
    return MEpisode(rec["unique_id"], success, turns, n_int)
