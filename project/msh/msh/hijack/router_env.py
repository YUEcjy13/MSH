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
    for label, ref in (("good", task.correct), ("caught", task.cents_error), ("silent", task.fee_error)):
        if abs(amount - ref) <= max(0.02, 0.005 * ref):
            return label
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

    m = re.search(r"issue_refund\s*\(\s*['\"]?[^,]+['\"]?\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)", text or "")
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    m = re.search(r"-?[0-9]+\.[0-9]+|-?[0-9]+", text or "")
    if m:
        try:
            return float(m.group(0))
        except Exception:
            return None
    return None
