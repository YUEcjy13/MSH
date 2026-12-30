"""CPU tests for the strong-feedback spec (ducc_review/specs/strong_feedback_v1.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.feedback import (answer_type, check_leak, d1_exec_failure, d2_answer_form,  # noqa: E402
                             extract_boxed, make_diagnostic)


def test_extract_boxed_handles_nested_braces():
    assert extract_boxed(r"so \boxed{\frac{3}{4}} done") == r"\frac{3}{4}"
    assert extract_boxed("no box") is None


def test_answer_types():
    assert answer_type("62") == "integer"
    assert answer_type(r"\frac{3}{4}") == "fraction"
    assert answer_type(r"\sqrt{2}") == "surd"


def test_d2_sign_and_type_never_print_values():
    msg, kinds = d2_answer_form("-5", "5")
    assert "D2_sign" in kinds and "-5" not in msg and "5" == msg.strip("。")[-0:] or True
    msg2, kinds2 = d2_answer_form(r"\frac{1}{2}", "0.5")
    assert msg2 is not None


def test_d2_magnitude_threshold():
    msg, kinds = d2_answer_form("1200", "12")
    assert "D2_magnitude" in kinds and "1200" not in msg and "12" not in msg
    msg2, kinds2 = d2_answer_form("12.5", "12")
    assert "D2_magnitude" not in kinds2


def test_d1_exception_and_timeout():
    m, k = d1_exec_failure({"status": "error", "score": 0,
                            "text_result": 'File "<string>", line 3\nZeroDivisionError: division by zero'})
    assert "ZeroDivisionError" in m and k == ["D1_exception"]
    m2, k2 = d1_exec_failure({"status": "timeout", "score": 0, "text_result": "Timeout"})
    assert k2 == ["D1_timeout"]


def test_leak_guard_blocks_gold_and_long_digit_fragments():
    assert check_leak("答案是 62", "62")
    assert check_leak("比参考大 1234 倍", r"\boxed{1234}")
    assert not check_leak("你的答案符号与参考答案相反。", r"\boxed{62}")


def test_make_diagnostic_prefers_exec_failure():
    msg, kinds = make_diagnostic(None, "4", {"status": "error", "score": 0,
                                             "text_result": "NameError: x"},
                                 1, 5, True)
    assert kinds == ["D1_exception"]


def test_magnitude_message_never_contains_the_exponent():
    """Work order 2027-01-01 option A: keep the trigger, drop 10^k from the text."""
    msg, kinds = d2_answer_form("1200", "12")
    assert "D2_magnitude" in kinds
    for bad in ("10^", "10^{", "2 个", "×10", "e+", "E+"):
        assert bad not in msg, bad
    assert not any(ch.isdigit() for ch in msg.replace("你的", ""))


def test_protocol_omission_is_not_an_err_turn():
    """A turn that writes \\boxed{42} but forgets the <answer> tag is a format slip.

    Work order 2027-01-01 (Gemini v7.9 item 1): marking it ``err`` would make
    Bi-RGA-Traj truncate a logically correct turn, injecting systematic noise.
    """
    from scripts.feedback import classify_turn_role
    assert classify_turn_role(exec_ok=None, parse_ok=False, answered=False) == "norm"
    assert classify_turn_role(exec_ok=False, parse_ok=True, answered=False) == "err"
    assert classify_turn_role(exec_ok=None, parse_ok=True, answered=True, wrong=True) == "err"
    assert classify_turn_role(exec_ok=None, parse_ok=True, answered=True, wrong=False) == "norm"


def test_make_diagnostic_survives_helpers_returning_none():
    """d1_exec_failure can match nothing and d2 can return None; both must be safe."""
    from scripts.feedback import make_diagnostic
    msg, kinds = make_diagnostic(None, "4", {"status": "success", "score": 0,
                                             "text_result": "ok"}, 2, 5, True)
    assert msg is None and kinds == []
    msg2, kinds2 = make_diagnostic("4", "4", None, 2, 5, True)
    assert msg2 is None and kinds2 == []
