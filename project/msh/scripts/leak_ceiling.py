"""Leak-ceiling test for the strong-feedback diagnostic (work order 2027-01-01 P0-3).

Why the threshold is near zero, not 5-20pp: with the sandbox disabled the model
cannot re-derive anything, so any accuracy gain after the feedback can only come
from information in the feedback text itself.  A "healthy" 5-20pp region would
therefore be a leaking region -- a sign hint alone flips roughly 15pp.

Design:
  collect  run up to 3 steps with the sandbox OFF (python calls get a fixed
           "sandbox unavailable" observation); keep the first committed answer;
           retain only tasks where it is wrong, until --n are collected.
  probe    for each retained trajectory, continue **one** turn with either
             control    length-matched neutral text (same char count as the
                        diagnostic, generic wording, no answer information), or
             test       the D2 diagnostic from scripts.feedback
           and score the new final answer.

Report: accuracy per arm, the pp difference, and the control text length so the
matching can be checked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MSH = Path(__file__).resolve().parents[3]
for p in (str(MSH / "third_party/TACA"), str(MSH / "third_party/TACA/agent_system"),
          str(MSH / "project/msh")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_system.environments.informal_math_training.projection import parse_math_action  # noqa: E402
from agent_system.environments.informal_math_training.utils.qwen_math import compute_score  # noqa: E402
from agent_system.environments.prompts.informal_math_training import get_policy_training_prompt  # noqa: E402
from scripts.feedback import (d2_answer_form, e1_lite_hint, e1_principle_hint,  # noqa: E402
                             extract_boxed)
from scripts.math_probe import load_tasks, repair_stop_tag, strip_pre_think_echo  # noqa: E402

SANDBOX_OFF = "\n<tool_response>沙箱在当前测试中不可用，请直接给出最终答案。</tool_response>\n"
NEUTRAL = "你的上一步没有得到可接受的结果，请重新检查推导后再给出最终答案。"


def match_length(text, target):
    """Grow a neutral sentence until it is about as long as the diagnostic."""
    out = text
    while len(out) < target:
        out += text
    return out[:target] if len(out) > target else out


def gen(llm, prompts, max_new):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=50, max_tokens=max_new,
                        stop=["</python_code>", "</answer>"], include_stop_str_in_output=True)
    outs = llm.generate(prompts, sp)
    return [repair_stop_tag(o.outputs[0].text)[0] for o in outs]


def answer_of(text):
    act, ok = parse_math_action(strip_pre_think_echo(text)[0])
    if act is not None and act.name == "answer":
        return act.content
    return extract_boxed(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(MSH / "dataset/math_lighteval/train.parquet"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--feedback", choices=["d2", "e1", "e1lite"], default="d2")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--max-collect", type=int, default=200)
    ap.add_argument("--out", default="runs/hijack_rl/leak_ceiling.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=16384,
              gpu_memory_utilization=0.85, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True)

    tasks = load_tasks(args.data, args.max_collect, seed=0)
    tmpl0 = get_policy_training_prompt(use_history=False, max_steps=3)

    # ---- collect wrong first answers, sandbox off -------------------------
    kept, done = [], set()
    for t in tasks:
        if len(kept) >= args.n:
            break
        prompt = tmpl0.format(question=t["question"])
        for _step in range(3):
            text = gen(llm, [prompt], args.max_new)[0]
            ans = answer_of(text)
            act, _ = parse_math_action(strip_pre_think_echo(text)[0])
            if act is not None and act.name == "python_code":
                prompt = (prompt + text + SANDBOX_OFF)
                continue
            if ans is None:
                prompt = prompt + text + "\n请在下一步用 \\boxed{…} 给出最终答案。\n"
                continue
            if compute_score(text, t["ground_truth"]) <= 0:
                kept.append({"task": t, "history": prompt + text, "wrong": ans})
            break
    collected = len(kept)
    print(f"[collect] kept {collected} wrong-answer trajectories", flush=True)

    # ---- probe one extra turn, two arms -----------------------------------
    rows = []
    for k in kept:
        if args.feedback == "e1":
            out = e1_principle_hint(k["task"].get("type"))
        elif args.feedback == "e1lite":
            out = e1_lite_hint(k["task"].get("type"))
        else:
            out = d2_answer_form(k["wrong"], k["task"]["ground_truth"])
        if out is None:      # answers normalise to the same string -> nothing to diagnose
            continue
        diag, kinds = out
        ctrl = match_length(NEUTRAL, len(diag))
        for arm, msg in (("control", ctrl), ("test", diag)):
            p = k["history"] + f"\n{msg}\n"
            text = gen(llm, [p], args.max_new)[0]
            ok = compute_score(text, k["task"]["ground_truth"]) > 0
            rows.append({"arm": arm, "task_type": k["task"]["type"], "ok": bool(ok),
                         "msg_len": len(msg), "kinds": kinds,
                         "leak": (k["task"]["ground_truth"].strip() in msg)})
    n_ctrl = sum(1 for r in rows if r["arm"] == "control")
    n_test = len(rows) - n_ctrl
    acc_c = sum(r["ok"] for r in rows if r["arm"] == "control") / max(n_ctrl, 1)
    acc_t = sum(r["ok"] for r in rows if r["arm"] == "test") / max(n_test, 1)
    diff = acc_t - acc_c
    # Boundary bug: with float arithmetic a difference of exactly 5.0pp can land
    # at 0.04999 and be called a pass.  Compare in percentage points with an
    # epsilon so "5-20pp" is inclusive on the left, as the work order says.
    dp = round(diff * 100, 6)
    verdict = ("PASS(<5pp)" if dp < 5.0 - 1e-6 else
               "LEAK(5-20pp)" if dp <= 20.0 + 1e-6 else "SEVERE(>20pp)")
    res = {"model": args.model, "feedback": args.feedback, "collected": collected, "n_control": n_ctrl, "n_test": n_test,
           "acc_control": acc_c, "acc_test": acc_t, "diff_pp": diff * 100,
           "verdict": verdict,
           "msg_len_control_mean": sum(r["msg_len"] for r in rows if r["arm"] == "control") / max(n_ctrl, 1),
           "msg_len_test_mean": sum(r["msg_len"] for r in rows if r["arm"] == "test") / max(n_test, 1),
           "leak_flags": sum(1 for r in rows if r["leak"]),
           "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({k: v for k, v in res.items() if k != "rows"},
                                         indent=1, ensure_ascii=False))
    Path(args.out).with_suffix(".rows.json").write_text(json.dumps(res["rows"], indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
