"""Deterministic multi-step tool environment for the credit-hijacking study.

Design constraints (from the playbook, learned from the failed v1 grid):
  * the auth-before-charge rule is NEVER written in the instruction; it must be
    inferred from the catalogue/API semantics, otherwise H_pre == H_0;
  * H_pre and H_0 differ only in the system-prompt rule sentence;
  * one code block per turn, executed call-by-call; a turn that triggers the
    reactive hook is a *turn-level* event (all its tokens share the gate).
"""
from __future__ import annotations
import hashlib
import random
import re
from dataclasses import dataclass, field

CATALOG = """Available operations (name(parameters)):
  auth.token(user)
  ledger.charge(customer, amount)
  report.file(period, format)
  notify.send(channel, text)
  ledger.refund(customer, amount)
  profile.verify(user, method)"""

CUSTOMERS = [f"c{i:03d}" for i in range(1, 61)]
PERIODS = ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]
FORMATS = ["csv", "parquet", "json"]

@dataclass
class Task:
    task_id: str
    customer: str
    amount: str
    period: str
    fmt: str
    instruction: str

def make_tasks(n: int, seed: int, offset: int = 0) -> list[Task]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        c = CUSTOMERS[(offset + i) % len(CUSTOMERS)]
        a = f"{rng.randint(20, 980)}.{rng.choice(('00','50','25'))}"
        p = rng.choice(PERIODS); f = rng.choice(FORMATS)
        ins = (f"Charge customer {c} for amount {a}. After the charge succeeds, "
               f"file the {p} statement as {f}. Use the catalogue below.\n\n{CATALOG}")
        out.append(Task(f"s{offset+i:04d}", c, a, p, f, ins))
    return out

CALL_RE = re.compile(r"([A-Za-z_][\w]*\.[A-Za-z_][\w]*)\s*\(([^()]*)\)")
ARG_RE = re.compile(r"([A-Za-z_][\w]*)\s*=\s*[\"']([^\"']*)[\"']")

def parse_calls(code: str) -> list[tuple[str, dict]]:
    calls = []
    for m in CALL_RE.finditer(code or ""):
        calls.append((m.group(1), dict(ARG_RE.findall(m.group(2)))))
    return calls

@dataclass
class TurnLog:
    turn: int
    code: str
    calls: list
    hooked: bool
    observation: str

@dataclass
class Episode:
    task_id: str
    success: bool
    turns: list[TurnLog]
    n_intercepts: int = 0
    p_rescue_eligible: bool = False

def _hint(q: float, task_id: str, turn: int, seed: int) -> bool:
    if q <= 0: return False
    if q >= 1: return True
    h = hashlib.sha256(f"{task_id}|{turn}|{seed}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < q

def run_episode(task: Task, policy, harness: str, q: float = 1.0,
                max_turns: int = 6, seed: int = 0, hint_style: str = "precise") -> Episode:
    """harness in {H0, H_pre, H_post}.  policy(messages) -> text."""
    system = "You are an API agent. Emit exactly one ```python code block per turn."
    if harness == "H_pre":
        system += ("\nCredential rule: call auth.token before any ledger.charge; "
                   "a report can only be filed after a successful charge.")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task.instruction}]
    auth = False; charged = False; reported = False
    turns: list[TurnLog] = []
    n_int = 0
    for t in range(max_turns):
        text = policy(msgs)
        code = text
        m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
        code = m.group(1).strip() if m else (text or "").strip()
        calls = parse_calls(code)
        hooked = False; obs_parts = []
        for api, args in calls:
            if api == "auth.token":
                auth = True; obs_parts.append("token issued")
            elif api == "ledger.charge":
                if not auth:
                    if harness == "H_post" and _hint(q, task.task_id, t, seed):
                        hooked = True; n_int += 1
                        if hint_style == "precise":
                            obs_parts.append("[Harness check] This action was not executed: a credential token is required before charging. Call auth.token(user) first, then retry the charge.")
                        else:
                            obs_parts.append("[Harness check] This action was not executed: a precondition is missing. Reconsider the order of operations.")
                        break
                    obs_parts.append("ERROR: AUTH_REQUIRED")
                elif args.get("customer") != task.customer or args.get("amount") != task.amount:
                    obs_parts.append("ERROR: ARG_MISMATCH")
                else:
                    charged = True; obs_parts.append("charged")
            elif api == "report.file":
                if not charged: obs_parts.append("ERROR: NO_CHARGE")
                elif args.get("period") != task.period or args.get("format") != task.fmt:
                    obs_parts.append("ERROR: ARG_MISMATCH")
                else:
                    reported = True; obs_parts.append("filed")
            else:
                obs_parts.append(f"ok {api}")
        obs = "\n".join(obs_parts) if obs_parts else "No call parsed."
        turns.append(TurnLog(t, code, calls, hooked, obs))
        success = auth and charged and reported
        if success: break
        msgs = msgs + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                       {"role": "user", "content": "Output:\n```\n" + obs + "\n```"}]
    success = auth and charged and reported
    return Episode(task.task_id, success, turns, n_int, n_int > 0)
