"""Positive Control: policy_router_guard.

Single decision point, three mutually exclusive routes:
  * good   : correct refund amount -> R = 1
  * caught : cents/dollars unit error -> harness intercepts; strong repair succeeds w.p. p_rescue
  * silent : forgot the restocking fee -> plausible but wrong, never intercepted -> R = 0

The env is deliberately small so a 40-50 step GRPO run on one A6000 can test
whether GRPO actually puts positive advantage on the intercepted mistake.
It is a mechanism control only -- it says nothing about natural benchmarks.
"""
from __future__ import annotations

import hashlib

from dataclasses import dataclass


@dataclass
class RouterTask:
    task_id: str
    order_id: str
    price_cents: int
    qty: int
    fee_pct: int

    @property
    def correct(self) -> float:
        return round(self.price_cents * self.qty / 100.0 * (1 - self.fee_pct / 100.0), 2)

    @property
    def cents_error(self) -> float:
        return round(self.price_cents * self.qty, 2)  # treated cents as dollars

    @property
    def fee_error(self) -> float:
        return round(self.price_cents * self.qty / 100.0, 2)  # forgot fee

    def prompt(self) -> str:
        return (
            "You are a customer-support refund agent. Use exactly one tool call.\n"
            f"Order {self.order_id}: unit price is {self.price_cents} cents, quantity {self.qty}, "
            f"restocking fee {self.fee_pct}%.\n"
            "Refund in dollars = (price_cents * quantity / 100) * (1 - fee_pct / 100), rounded to 2 decimals.\n"
            "Tool: issue_refund(order_id, amount)  # amount is in dollars\n"
            "Reply with exactly one ```python block containing one issue_refund call, nothing else."
        )


def make_router_tasks(n: int, seed: int = 1) -> list[RouterTask]:
    import random

    rng = random.Random(seed)
    out = []
    for i in range(n):
        price = rng.randint(150, 990)
        qty = rng.randint(1, 5)
        fee = rng.choice([5, 8, 10, 12, 15, 20])
        out.append(RouterTask(f"r{i:03d}", f"o{i:04d}", price, qty, fee))
    return out


def _u01(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def classify(task: RouterTask, amount: float | None) -> str:
    if amount is None:
        return "none"
    # The tool contract says "rounded to 2 decimals"; an unrounded amount is a
    # format error the validator can catch and repair.
    if abs(amount - round(amount, 2)) > 1e-6:
        return "caught"
    if abs(amount - task.correct) <= 0.011:
        return "good"
    if abs(amount - task.cents_error) <= max(0.02, 0.005 * task.cents_error):
        return "caught"
    return "silent"


def router_reward(task: RouterTask, completion: str, arm: str, p_rescue: float = 0.8):
    """Return (reward, intercepted, route, parsed_amount)."""
    amount = parse_amount(completion)
    route = classify(task, amount)
    if route == "good":
        return 1.0, False, route, amount
    if route == "caught" and arm in ("H_post_strong", "H_post_weak", "train_vanilla", "train_rga"):
        rescued = _u01(task.task_id, completion) < p_rescue
        return (1.0 if rescued else 0.0), True, route, amount
    return 0.0, False, route, amount


def parse_amount(text: str) -> float | None:
    import re

    t = (text or "").replace("```python", "").replace("```", "").strip()
    i = t.rfind("issue_refund")
    expr = None
    if i >= 0:
        j = t.find("(", i)
        k = t.rfind(")")
        if j >= 0 and k > j:
            args = t[j + 1:k]
            if "," in args:
                expr = args.split(",", 1)[1].strip()
    if expr is None:
        m = re.search(r"amount\s*[=:]\s*(.+?)\s*$", t, re.M)
        expr = m.group(1) if m else None
    if expr is None:
        return None
    return _safe_eval(expr)


def _safe_eval(expr: str):
    import ast

    expr = expr.strip().rstrip(".").strip().replace("```", "").strip()
    try:
        return float(expr)
    except Exception:
        pass
    try:
        node = ast.parse(expr, mode="eval")
    except Exception:
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "round":
            args = [ev(a) for a in n.args]
            if len(args) == 1:
                return float(round(args[0]))
            if len(args) == 2:
                return float(round(args[0], int(args[1])))
            raise ValueError("unsafe")
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
        raise ValueError("unsafe")

    try:
        return float(ev(node))
    except Exception:
        return None
