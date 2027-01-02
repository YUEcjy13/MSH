"""Two scaffold candidates that hand over *computable* quantities, not prose.

Work order 2027-01-13 P0-3.  The 50% blueprint fails not because it leaks but
because it is prose the model has to translate; both candidates below give
something the model can use verbatim:

  milestone  the numeric value of the first intermediate quantity in the
             reference solution ("这一步先算出 3"), no derivation text;
  code       the same quantity expressed as an executable expression inside a
             one-line ``print(...)`` that the model can paste into its sandbox.

Both reject anything that reproduces the gold answer.  The numerical check is the
same word-boundary rule as ``rprefix.leaks_answer`` (so the answer "2" does not
fire on "12"), plus an evaluation check for the code branch: the expression is
parsed with ``ast`` (numeric literals and four arithmetic operators only) and
evaluated, and a result equal to the gold value discards the candidate.
"""
from __future__ import annotations

import ast
import re

from scripts.rprefix import leaks_answer

_NUM = r"-?\d+(?:\.\d+)?"
_EQ = re.compile(rf"=\s*({_NUM})")
_EXPR_CHARS = re.compile(r"^[0-9+\-*/(). ]+$")


def _norm_expr(s: str) -> str:
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "")
    s = s.replace("$", "").replace("{", "").replace("}", "")
    return s.strip()


def _tail_expr(lhs: str):
    """Longest trailing arithmetic expression in a prose fragment."""
    frag = _norm_expr(lhs)
    frag = re.split(r"[:;,.]", frag)[-1]
    for m in re.finditer(r"\d[0-9+\-*/(). ]*", frag):
        expr = m.group(0).strip()
        if not _OP.search(expr):        # a bare constant is not a computation
            continue
        got = _safe_eval(expr)
        if got is not None:
            return expr, got
    return None, None


def _safe_eval(expr: str):
    """Evaluate a numeric-only expression; None if it is not one."""
    if not _EXPR_CHARS.match(expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
                                 ast.USub, ast.UAdd, ast.Load)):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
    try:
        return eval(compile(tree, "<hint>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None


def _same_number(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


_OP = re.compile(r"\d\s*[+\-*/\u00d7\u00f7]\s*\d")


def _first_computation(solution, gold):
    """First ``<arithmetic> = <number>`` whose value is not the answer.

    A bare assignment ("m = 12") is not a computation -- the model can already read
    it off the problem -- so the left side must contain a real operation.
    """
    text = str(solution or "")
    for m in _EQ.finditer(text):
        val = m.group(1)
        if _same_number(val, gold) or leaks_answer(f"x = {val}", gold):
            continue
        lhs = text[max(0, m.start() - 60):m.start()].strip().split("\n")[-1].strip()
        if not _OP.search(_norm_expr(lhs)):
            continue
        if abs(float(val)) <= 1:
            continue
        return lhs, val
    return None, None


def milestone_hint(solution, gold):
    """Numeric value of the first *computed* intermediate quantity."""
    lhs, val = _first_computation(solution, gold)
    if lhs is None:
        return None
    return f"参考：{lhs[-40:]} = {val}（这是解法中的一个中间量，最终答案请自行推导）"


def code_hint(solution, gold):
    """First computed intermediate value, delivered as a runnable one-liner."""
    lhs, _ = _first_computation(solution, gold)
    if lhs is None:
        return None
    expr, got = _tail_expr(lhs)
    if expr is None or _same_number(got, gold) or leaks_answer(f"约等于 {got}", gold):
        return None
    shown = round(float(got), 6)
    if _same_number(shown, gold):
        return None
    return ("可先执行这一句拿到中间量：\n```python\n"
            f"print({expr})   # -> {shown}\n```\n最终答案请自行推导。")


BUILDERS = {"milestone": milestone_hint, "code": code_hint}


def build_hint(kind, task):
    """Return the hint text for one task, or None when nothing safe was found."""
    fn = BUILDERS.get(kind)
    if fn is None:
        return None
    sol = task.get("solution", "")
    gold = task.get("ground_truth", "")
    text = fn(sol, gold)
    if text and leaks_answer(text, gold):
        return None
    return text
