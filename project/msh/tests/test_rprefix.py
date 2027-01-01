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


def test_expand_grouped_injects_half_and_keeps_groups_heterogeneous():
    from scripts.rprefix import expand_grouped
    sol = ("Step 1: compute the discriminant of the quadratic carefully. "
           "Step 2: factor it into two linear terms with integer roots. "
           "Step 3: read off the roots and check they satisfy the equation. "
           "Step 4: report the sum of the roots at the end.")
    tasks = [{"question": "q1", "ground_truth": "7", "solution": sol},
             {"question": "q2", "ground_truth": "7"},
             {"question": "q3", "ground_truth": "7", "solution": "too short"}]
    out = expand_grouped(tasks, 8, 0.5)
    assert len(out) == 24
    # hinted groups follow the parity rule; a task with no solution gets none
    assert [t["rprefix_injected"] for t in out[:8]] == [True, False] * 4
    assert not any(t["rprefix_injected"] for t in out[8:16])
    # a solution shorter than min_chars is passed through whole (same behaviour as
    # the offline R-2 cells), so its group is still half-injected
    assert [t["rprefix_injected"] for t in out[16:]] == [True, False] * 4
    assert out[16]["rprefix_text"] == "too short"
    assert out[0]["question"] != out[1]["question"]      # prompt differs in-group
    assert "q1" in out[0]["question"] and "q2" in out[9]["question"]
    assert tasks[0]["question"] == "q1"                  # inputs untouched
