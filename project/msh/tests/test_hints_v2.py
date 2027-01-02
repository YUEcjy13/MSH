"""Candidate hints must be computable and must never contain the answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.hints_v2 import build_hint, code_hint, milestone_hint  # noqa: E402
from scripts.rprefix import leaks_answer  # noqa: E402

SOL = (r"First compute the discriminant $D = 49 - 24 = 25$. Then the roots are "
       r"$(-7 \pm 5)/2$, so the smaller root is $-6$ and the larger one is $-1$.")


def test_milestone_gives_an_intermediate_value():
    h = milestone_hint(SOL, "-1")
    assert h is not None and "49" in h          # first intermediate, not the answer
    assert not leaks_answer(h, "-1")


def test_milestone_rejects_when_the_only_value_is_the_answer():
    assert milestone_hint(r"we obtain = 7 immediately.", "7") is None


def test_code_hint_emits_a_runnable_print():
    sol = r"Step: 3 \times 4 + 2 = 14 is the intermediate count, answer is 9."
    h = code_hint(sol, "9")
    assert h is not None and "print(" in h
    assert "14" in h
    assert not leaks_answer(h, "9")


def test_code_hint_refuses_an_expression_equal_to_the_gold():
    assert code_hint(r"we get 3 \times 3 = 9 and then stop.", "9") is None


def test_code_hint_refuses_non_numeric_expressions():
    assert code_hint(r"the sum x + y = 12 here.", "5") is None


def test_build_hint_dispatch_and_leak_guard():
    t = {"solution": SOL, "ground_truth": "-1"}
    assert build_hint("milestone", t)
    assert build_hint("nope", t) is None
    assert build_hint("code", {"solution": "a + b = 3", "ground_truth": "3"}) is None
