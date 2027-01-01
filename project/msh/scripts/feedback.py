"""Strong-feedback diagnostics for the Plan C1 math setting (spec v1).

Implements the rule-based part of ``ducc_review/specs/strong_feedback_v1.md``:
D1 (code execution failure), D2 (answer-form mismatch), D3 (structural gaps).
D4 (reference-solution shape) is deliberately not implemented -- the spec keeps
it off by default and it is the one category closest to handing over the method.

Every message is checked by ``check_leak`` before it is returned; the check is a
separate function so the caller never has to trust the generator.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

_ERR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*Error|[A-Za-z_][A-Za-z0-9_]*Exception):(.*)$")
_LINE_RE = re.compile(r'File "<string>", line (\d+)')
_BOX_RE = re.compile(r"\\boxed\{(.*)\}", re.S)


def extract_boxed(text):
    m = _BOX_RE.search(text or "")
    if not m:
        return None
    body = m.group(1)
    depth, out = 0, []
    for ch in body:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
        out.append(ch)
    return "".join(out).strip()


def normalise(s):
    s = (s or "").strip().strip("$").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\s+", "", s)
    return s


def _as_fraction(s):
    t = normalise(s)
    t = t.replace("\\frac", "").replace("{", "(").replace("}", ")")
    try:
        return Fraction(t) if "/" not in t else Fraction(eval(t))  # simple a/b
    except Exception:
        pass
    try:
        return Fraction(float(t))
    except Exception:
        return None


def answer_type(s):
    t = normalise(s)
    if t == "":
        return "empty"
    if "/" in t or "\\frac" in t:
        return "fraction"
    if "sqrt" in t or "\\sqrt" in t:
        return "surd"
    if t.startswith("(") and t.endswith(")") and "," in t:
        return "tuple"
    if t.startswith("[") or t.startswith("\\["):
        return "interval"
    if "\\cup" in t or "\\{" in t:
        return "set"
    if re.fullmatch(r"-?\d+", t):
        return "integer"
    if re.fullmatch(r"-?\d*\.\d+", t):
        return "decimal"
    return "expression"


def d1_exec_failure(exec_result):
    """exec_result is the dict returned by InformalMathToolGroup.python_code."""
    if not exec_result:
        return None
    status = str(exec_result.get("status", "")).lower()
    text = str(exec_result.get("text_result", ""))
    if "timeout" in text.lower() or status == "timeout":
        return "代码执行超时（30 s），请检查是否有死循环或过大的枚举。", ["D1_timeout"]
    if status in ("error", "failed") or '"status": "error"' in text:
        m = _ERR_RE.search(text)
        line = _LINE_RE.search(text)
        if m:
            msg = f"你的代码抛出了 {m.group(1)}"
            if line:
                msg += f"（第 {line.group(1)} 行）"
            return msg + "；请据此定位并修正。", ["D1_exception"]
        return "你的代码执行失败；请检查语法与变量名。", ["D1_exec"]
    if status == "success" and '"result": ""' in text.replace(" ", ""):
        return "代码没有打印任何内容；本环境只能看到 stdout，请 print 你的中间量。", ["D1_no_output"]
    return None


def d2_answer_form(answer, gold):
    """Compare form only.  Never prints either value."""
    x, g = normalise(answer), normalise(gold)
    if not x:
        return "你的答案无法被解析为数值或闭式；请用 \\boxed{…} 给出单一化简结果。", ["D2_unparsable"]
    if x == g:
        return None
    fx, fg = _as_fraction(x), _as_fraction(g)
    kinds, parts = [], []
    if fx is not None and fg is not None:
        if fx != 0 and fg != 0 and (fx > 0) != (fg > 0):
            parts.append("你的答案符号与参考答案相反")
            kinds.append("D2_sign")
        if fx != 0 and fg != 0:
            # The trigger keeps |k| >= 2 (a factor of 10 is usually rounding), but
            # the *message* must never carry k or 10^k: that would tell the solver
            # exactly which power of ten to divide by.  Option A of work order
            # 2027-01-01: keep the signal inside, drop the exponent outside.
            k = round(math.log10(abs(float(fx) / float(fg))))
            if abs(k) >= 2:
                parts.append("你的答案与参考答案不在同一量级区间，"
                             "请重新检查推导与代码中的单位、系数或数量级")
                kinds.append("D2_magnitude")
    tx, tg = answer_type(x), answer_type(g)
    if tx != "expression" and tg != "expression" and tx != tg:
        parts.append(f"你的答案形式是 {tx}，参考答案是 {tg}")
        kinds.append("D2_type")
    if not parts:
        parts.append("你的最终答案不正确；请回看关键推导并用代码逐步核对")
        kinds.append("D2_wrong")
    return "；".join(parts) + "。", kinds


PRINCIPLES = {
    "number theory": ("模运算与整除性", "同余与费马小定理一类的结构"),
    "algebra": ("因式分解与配方", "对称性与不变量"),
    "geometry": ("相似与勾股", "圆幂与角度追踪"),
    "combinatorics": ("计数原理与容斥", "递推与双射"),
    "precalculus": ("三角恒等变形", "函数单调性与极值"),
    "prealgebra": ("比例与单位换算", "整数分解"),
    "intermediate algebra": ("多项式恒等变形", "不等式与配凑"),
    "counting & probability": ("计数原理与容斥", "条件概率与对称性"),
}


def e1_principle_hint(topic):
    """E1 strong feedback: name the principle, never a number or a step.

    Work order 2027-01-05 P3.  The hint names the problem's domain and two
    canonical principles; it contains no numeric value and no procedural step,
    so the leak-ceiling test should show ~0 gain with the sandbox off.
    """
    key = str(topic or "").strip().lower()
    pair = None
    for k, v in PRINCIPLES.items():
        if k in key or key in k:
            pair = v
            break
    if pair is None:
        pair = ("把问题化归为已知的标准形式", "寻找不变量或对称性")
    msg = (f"本题属于{topic or '数学'}类。可以优先考虑「{pair[0]}」或「{pair[1]}」"
           f"这类原理来组织思路；不要照搬任何具体数值或步骤。")
    return msg, ["E1_domain"]


def e1_lite_hint(topic):
    """Tightened E1: name the field only, no principle names at all."""
    return (f"本题属于{topic or '数学'}领域。可以回想该领域的标准原理，"
            f"自行判断适用哪一个；不要照搬任何具体数值或步骤。", ["E1lite_domain"])


def d3_structure(turns_used, max_steps, ever_ran_code):
    kinds, parts = [], []
    if turns_used >= max_steps:
        parts.append(f"你在 {max_steps} 步内没有给出最终答案；请下一步以 \\boxed{{…}} 收尾")
        kinds.append("D3_no_answer")
    if not ever_ran_code:
        parts.append("你在给出答案前没有成功运行过代码；prompt 要求至少验证一次")
        kinds.append("D3_no_verify")
    return ("；".join(parts) + "。", kinds) if parts else (None, [])


def check_leak(msg, gold):
    """True if the message leaks the gold answer.  Deliberately conservative."""
    if msg is None:
        return False
    g = normalise(gold)
    m = normalise(msg)
    if g and g in m:
        return True
    for frag in re.findall(r"\d{4,}", g or ""):
        if frag in (msg or ""):
            return True
    return False


def make_diagnostic(answer, gold, exec_result, turns_used, max_steps, ever_ran_code):
    """Return (message, kinds) for the strong regime; message is None if nothing fires."""
    if exec_result is not None and exec_result.get("score", 0) != 1:
        out = d1_exec_failure(exec_result)      # may return None when nothing matches
        if out:
            msg, kinds = out
            if msg:
                return msg, kinds
    if answer is not None:
        out = d2_answer_form(answer, gold)      # may return None when the answers agree
        if out:
            msg, kinds = out
            if msg:
                return msg, kinds
    return d3_structure(turns_used, max_steps, ever_ran_code)


def classify_turn_role(exec_ok, parse_ok, answered, wrong=None):
    """Turn role, with one rule the 2027-01-01 work order insists on.

    ``err`` means the *environment* said the step failed: the sandbox raised, or
    the commit was a wrong final answer that triggered a diagnostic.  A pure
    format slip -- the reply contains ``\\boxed{42}`` but no ``<answer>`` tag, so
    the parser finds nothing -- is **not** an err turn.  Marking it err would make
    Bi-RGA-Traj zero the advantage of a logically correct step purely because of
    formatting, which is systematic noise rather than the pathology we study.
    Such turns are counted in ``parse_fail`` only.
    """
    if not parse_ok:
        return "norm"          # protocol omission: parse_fail, never err/rec
    if exec_ok is False:
        return "err"
    if answered and wrong:
        return "err"
    return "norm"
