"""R-Prefix construction: no answer leakage, sentence boundary, unconditional injection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.rprefix import build_prefix, hint_for, leaks_answer, strip_answer  # noqa: E402

SOL = (r"First we note that the sum is symmetric. Then apply Cauchy-Schwarz to get "
       r"an upper bound of 12. Combining with the lower bound gives the value "
       r"\boxed{7}. The final answer is 7.")


def test_strip_answer_removes_boxed_and_tail():
    out = strip_answer(SOL)
    assert "\\boxed" not in out and "final answer" not in out.lower()


def test_prefix_ends_on_a_sentence_boundary():
    p = build_prefix(SOL, frac=0.6)
    assert p and p[-1] in ".!?"
    assert "\\boxed" not in p


def test_prefix_does_not_leak_the_gold():
    p = build_prefix(SOL, frac=0.9)
    assert not leaks_answer(p, "7")


def test_leaks_answer_detects_a_gold_inside():
    assert leaks_answer("we get 12 by Cauchy", "12")


def test_hint_is_unconditional_balanced_half():
    task = {"solution": SOL}
    got = [hint_for(task, i, balanced=True)[1] for i in range(8)]
    assert got == [True, False] * 4


def test_hint_not_conditioned_on_error_flag():
    # there is deliberately no error argument: the signature cannot depend on it
    import inspect
    sig = inspect.signature(hint_for).parameters
    assert not any("err" in k for k in sig)
