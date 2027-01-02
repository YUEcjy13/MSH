"""Plan C1 probe: TACA's Python-sandbox math setting, rollout only.

Work order 2026-12-31c step 2.  Reuses TACA's own pieces rather than
re-implementing them:

  prompt   agent_system.environments.prompts.informal_math_training
           (NO_HIS on turn 0, WITH_HIS afterwards, with the same
           ``[Action k: ..., Observation k: ...]`` memory lines)
  parse    projection.parse_math_action
  tool     tools.manager.InformalMathToolGroup.python_code (subprocess sandbox)
  reward   utils.qwen_math.compute_score -- TACA's rule-based verifier

One deviation, forced by the offline image: ``utils.math_verify`` needs the
HuggingFace ``math_verify`` package, which is not installed and cannot be fetched
here, so the rule-based verifier TACA ships as its fallback is used instead.
That is recorded in the result as ``verifier = "qwen_math"``.

Two hard gates before any 128-episode run:
  tool_call_traj_frac >= 0.50   (TIR.pdf Table 1: Qwen3-4B-Thinking calls tools
                                 only 0.07/question; if the model never calls
                                 Python there is no err/rec structure at all)
  parse_fail_rate < 0.05
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

MSH = Path(__file__).resolve().parents[3]
TACA = MSH / "third_party/TACA"
for p in (str(TACA), str(TACA / "agent_system"), str(MSH / "project/msh")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_system.environments.informal_math_training.projection import parse_math_action  # noqa: E402
from agent_system.environments.informal_math_training.utils.qwen_math import compute_score  # noqa: E402
from agent_system.environments.prompts.informal_math_training import get_policy_training_prompt  # noqa: E402
from tools.manager import InformalMathToolGroup  # noqa: E402
from scripts.feedback import (check_leak, classify_turn_role, e1_lite_hint,  # noqa: E402
                             e1_principle_hint, make_diagnostic)


def load_tasks(path: str, n: int, seed: int, levels=("Level 3", "Level 4", "Level 5")):
    df = pd.read_parquet(path)
    df = df[df["level"].isin(levels)].reset_index(drop=True)
    rng = __import__("random").Random(seed)
    idx = list(range(len(df)))
    rng.shuffle(idx)
    out = []
    for i in idx[:n]:
        row = df.iloc[i]
        sol = str(row["solution"])
        j = sol.rfind("\\boxed{")
        if j < 0:
            continue
        depth, k = 0, j + len("\\boxed{")
        start = k
        while k < len(sol):
            if sol[k] == "{":
                depth += 1
            elif sol[k] == "}":
                if depth == 0:
                    break
                depth -= 1
            k += 1
        out.append({"question": str(row["problem"]), "ground_truth": sol[start:k].strip(),
                    "level": str(row["level"]), "type": str(row["type"]),
                    "solution": sol})
    return out


def repair_stop_tag(text):
    """Re-attach a closing tag that vLLM dropped when it cut on the stop string.

    Scope, deliberately narrow (work order 2027-01-01 P0-4): this only covers
    "an opening tag after the last </think> with no matching closing tag".  It
    does **not** rescue a tag that sits inside <think>, and it does not rescue a
    reply with no tag at all -- those stay parse failures.

    ``include_stop_str_in_output=True`` is supposed to keep it, but in practice
    only ~69% of replies end with the tag (stop_tag_present_rate), so the other
    31% reach the parser as an unterminated block and count as parse failures.
    Repair only when the reply has an opening tag after its last </think> and no
    matching closing tag anywhere after it.
    """
    if not text:
        return text, False
    end = text.rfind("</think>")
    tail = text[end + len("</think>"):] if end != -1 else text
    for tag in ("python_code", "answer"):
        if f"<{tag}>" in tail and f"</{tag}>" not in tail:
            return text + f"</{tag}>", True
    return text, False


def strip_pre_think_echo(text):
    """Drop everything the model writes before its first <think>.

    Both models open the reply by quoting the instruction line, which itself
    contains ``<answer>`` / ``<python_code>`` literals.  TACA's parser counts
    action openings in the text outside <think>, so the echo turns one real
    action into "two openings" and the reply is flagged invalid.  The prompt's
    contract is "think first, then act", so text before <think> is echo.
    """
    i = text.find("<think>")
    if i <= 0:
        return text, False
    return text[i:], True


def parse_action_after_think(text):
    """Parse the action the model committed to, ignoring any echo of the prompt.

    TACA's parse_math_action takes the first tag in the reply.  Both Qwen models
    start by quoting the instruction line that contains ``<answer>`` (and the
    python one), so the first tag lands inside the echo and the real action is
    lost -- the same failure we hit on SciWorld with the quoted ``<action>``.
    The prompt's own contract is "think, THEN act", so reading after the last
    ``</think>`` implements that contract and is a strict generalisation: when
    the model does not echo, both readings return the same thing.  The
    disagreement is measured, not assumed.
    """
    text, echo = strip_pre_think_echo(text)
    whole = parse_math_action(text)
    end = text.rfind("</think>")
    if end == -1:
        return whole[0], whole[1], False
    tail = parse_math_action(text[end + len("</think>"):])
    chosen = tail if tail[0] is not None else whole
    differs = (chosen[0] is None) != (whole[0] is None) or (
        chosen[0] is not None and whole[0] is not None and
        (chosen[0].name != whole[0].name or chosen[0].content != whole[0].content))
    return chosen[0], chosen[1], differs


def _tok_len(tok, text):
    return (len(tok(text, add_special_tokens=False)["input_ids"])
            if tok is not None else max(1, len(text) // 4))


def _tool_span_ntok(tok, text):
    """Tokens inside <python_code>…</python_code> (TACA's Z when present)."""
    i = text.find("<python_code>")
    if i == -1:
        return 0
    j = text.find("</python_code>", i)
    seg = text[i:j + len("</python_code>")] if j != -1 else text[i:]
    return _tok_len(tok, seg)


def record_turn(s, tok, text, role, has_tool):
    s["turns_detail"].append({"role": role, "ntok": _tok_len(tok, text),
                              "has_tool_call": bool(has_tool),
                              "ntok_tool": _tool_span_ntok(tok, text) if has_tool else 0})


def build_prompt(task, step, memory_lines, max_steps):
    if step == 0:
        return get_policy_training_prompt(use_history=False, max_steps=max_steps).format(
            question=task["question"])
    return get_policy_training_prompt(use_history=True, max_steps=max_steps).format(
        question=task["question"], memory_context="\n".join(memory_lines), step_count=step)


def run(llm, tok, tasks, args, temperature, dumps=None):
    from vllm import SamplingParams
    tool = InformalMathToolGroup(log_requests=False,
                                 tool_config={"enable_python_code": True,
                                              "python_code_timeout": 30})
    state = [{"task": t, "memory": [], "actions": [], "turns": 0, "done": False,
              "tool_calls": 0, "tool_errors": 0, "parse_fail": 0,
              "roles": [], "reward": 0.0, "answer": None,
              "diag_kinds": [], "feedback_tokens": 0, "leak": False,
              "ran_code": False, "turns_detail": []} for t in tasks]
    total_tok = 0
    t0 = time.time()
    for step in range(args.max_steps):
        active = [s for s in state if not s["done"]]
        if not active:
            break
        prompts = [build_prompt(s["task"], s["turns"], s["memory"], args.max_steps)
                   for s in active]
        kw = {}
        if args.stop_tags:
            # Work order 2026-12-31f P1: cut the reply at the first completed action
            # so one step carries exactly one action.  include_stop_str_in_output
            # keeps the closing tag; vLLM otherwise strips it and the parser then
            # sees an unterminated block (the trap the order flagged).
            kw.update(stop=["</python_code>", "</answer>"],
                      include_stop_str_in_output=True)
        sp = SamplingParams(temperature=temperature, top_p=args.top_p, top_k=args.top_k,
                            max_tokens=args.max_new, **kw)
        outs = llm.generate(prompts, sp)
        texts = [o.outputs[0].text for o in outs]
        total_tok += sum(len(o.outputs[0].token_ids) for o in outs)
        for s, text in zip(active, texts):
            text, repaired = repair_stop_tag(text)
            s.setdefault("stop_repaired", 0)
            s["stop_repaired"] += int(repaired)
            s["turns"] += 1
            s["actions"].append(text)
            if dumps is not None and len(dumps) < args.dump_n:
                dumps.append({"level": s["task"]["level"], "turn": s["turns"],
                              "prompt_tail": prompts[active.index(s)][-400:],
                              "completion": text})
            stripped, echoed = strip_pre_think_echo(text)
            s.setdefault("echo_stripped", 0)
            s["echo_stripped"] += int(echoed)
            act, ok, differs = parse_action_after_think(text)
            s.setdefault("reading_differs", 0)
            s["reading_differs"] += int(differs)
            if act is None or not ok:
                s["parse_fail"] += 1
            # done when: no parseable action, or the action is the final answer,
            # or the step budget is spent (this mirrors InformalMathTrainingEnv.step)
            if act is None or act.name != "python_code" or s["turns"] >= args.max_steps:
                s["answer"] = (act.content if act is not None and act.name == "answer" else None)
                reward = float(compute_score("".join(s["actions"]), s["task"]["ground_truth"]) > 0)
                s["reward"] = reward
                # Strong regime (spec v1): a wrong final answer that still has
                # turns left gets a structured diagnostic instead of ending the
                # episode -- that is what makes the recovery turn exist at all.
                if args.feedback in ("strong", "e1", "e1lite") and reward == 0.0 and s["turns"] < args.max_steps:
                    if args.feedback == "e1":
                        msg, kinds = e1_principle_hint(s["task"].get("type"))
                    elif args.feedback == "e1lite":
                        msg, kinds = e1_lite_hint(s["task"].get("type"))
                    else:
                        msg, kinds = make_diagnostic(s["answer"], s["task"]["ground_truth"], None,
                                                     s["turns"], args.max_steps, s["ran_code"])
                    if msg and not check_leak(msg, s["task"]["ground_truth"]):
                        s["diag_kinds"].extend(kinds)
                        s["feedback_tokens"] += _tok_len(tok, msg)
                        s["memory"].append(f"[Action {s['turns']}: '{text}', Observation {s['turns']}: '<diagnostic>{msg}</diagnostic>']")
                        role = classify_turn_role(exec_ok=None, parse_ok=True,
                                                  answered=True, wrong=True)
                        s["roles"].append(role)
                        record_turn(s, tok, text, role, has_tool=False)
                        continue
                    if msg:
                        s["leak"] = True
                s["done"] = True
                s["roles"].append("norm")
                record_turn(s, tok, text, "norm", has_tool=False)
                continue
            s["tool_calls"] += 1
            s["ran_code"] = True
            res = tool.execute_tool("python_code", {"code": act.content})
            ok_exec = int(res.get("score", 0)) == 1
            s["tool_errors"] += int(not ok_exec)
            obs = str(res.get("text_result", ""))[:4000]
            if s["tool_calls"] == 1 and s["task"].get("rprefix_text"):
                obs = ("[参考蓝图，仅供组织思路；答案必须自行推导]\n"
                       + s["task"]["rprefix_text"] + "\n" + obs)
            if args.feedback == "strong" and not ok_exec:
                msg, kinds = make_diagnostic(None, s["task"]["ground_truth"], res,
                                             s["turns"], args.max_steps, s["ran_code"])
                if msg and not check_leak(msg, s["task"]["ground_truth"]):
                    obs += f"\n<diagnostic>{msg}</diagnostic>"
                    s["diag_kinds"].extend(kinds)
                    s["feedback_tokens"] += _tok_len(tok, msg)
                elif msg:
                    s["leak"] = True
            role_t = "err" if not ok_exec else ("rec" if s["roles"][-1:] == ["err"] else "norm")
            s["roles"].append(role_t)
            record_turn(s, tok, text, role_t, has_tool=True)
            s.setdefault("stop_seen", 0)
            s["stop_seen"] += int(("<\u002fpython_code>" in text) or ("<\u002fanswer>" in text))
            s["memory"].append(f"[Action {s['turns']}: '{text}', Observation {s['turns']}: '{obs}']")
    wall = time.time() - t0
    return state, wall, total_tok


def _mgm(state, g):
    """Removed gradient mass under the biTraj rule, the quantity the order calls MGM."""
    groups = [state[i:i + g] for i in range(0, len(state), g)]
    tot = rem = 0.0
    for grp in groups:
        R = [s["reward"] for s in grp]
        mu = sum(R) / len(R)
        sd = (sum((x - mu) ** 2 for x in R) / len(R)) ** 0.5
        for s in grp:
            a = (s["reward"] - mu) / sd if sd > 0 else 0.0
            w = max(1, s["turns"])
            tot += abs(a) * w
            if a > 0:
                rem += a * sum(1 for r in s["roles"] if r == "err")
            if a < 0:
                rem += (-a) * sum(1 for r in s["roles"] if r == "rec")
    return (rem / tot) if tot else 0.0


def summarise(state, args, wall, total_tok):
    n = len(state)
    g = args.g
    groups = [state[i:i + g] for i in range(0, n, g)]
    for grp in groups:
        R = [s["reward"] for s in grp]
        mu = sum(R) / len(R)
        sd = (sum((x - mu) ** 2 for x in R) / len(R)) ** 0.5
        for s in grp:
            s["adv"] = (s["reward"] - mu) / sd if sd > 0 else 0.0
    turns = sum(s["turns"] for s in state) or 1
    mixed = sum(1 for grp in groups if len({s["reward"] for s in grp}) > 1)
    calls = sum(s["tool_calls"] for s in state)
    prev = 0
    for grp in groups:
        hot = any((("err" in s["roles"]) and s["adv"] > 0) or
                  (("rec" in s["roles"]) and s["adv"] < 0) for s in grp)
        prev += hot
    return {
        "n_episodes": n, "n_groups": len(groups),
        "R": sum(s["reward"] for s in state) / max(n, 1),
        "tool_call_traj_frac": sum(1 for s in state if s["tool_calls"] > 0) / max(n, 1),
        "tool_calls_total": calls,
        "exec_error_rate": (sum(s["tool_errors"] for s in state) / calls) if calls else None,
        "parse_fail_rate": sum(s["parse_fail"] for s in state) / turns,
        "reading_differs_rate": sum(s.get("reading_differs", 0) for s in state) / turns,
        "echo_stripped_rate": sum(s.get("echo_stripped", 0) for s in state) / turns,
        # Dual parsing (work order 2027-01-01): strict counts only a real action
        # tag; loose also accepts a bare \boxed{} as a committed answer.  The gap
        # between them is exactly the protocol-omission population.
        "parse_fail_strict": sum(s["parse_fail"] for s in state) / turns,
        "parse_fail_loose": sum(1 for s in state for a in s["actions"]
                                if ("<python_code>" not in a and "<answer>" not in a
                                    and "\\boxed" not in a)) / turns,
        "protocol_omission_rate": sum(1 for s in state for a in s["actions"]
                                      if ("<answer>" not in a and "\\boxed" in a)) / turns,
        "no_tag_rate": sum(1 for s in state for a in s["actions"]
                           if ("<python_code>" not in a and "<answer>" not in a)) / turns,
        "stop_tag_present_rate": sum(s.get("stop_seen", 0) for s in state) / turns,
        "stop_repaired_rate": sum(s.get("stop_repaired", 0) for s in state) / turns,
        "mean_turns": turns / max(n, 1),
        "frac_mixed_groups": mixed / max(len(groups), 1),
        "pathology_prevalence": prev / max(len(groups), 1),
        "cost": {"wall_s": wall, "gen_tokens": total_tok,
                 "tokens_per_s": total_tok / wall if wall else None,
                 "s_per_episode": wall / max(n, 1)},
        "feedback_regime": args.feedback,
        "diag_kinds": {k: sum(1 for s in state for x in s["diag_kinds"] if x == k)
                       for k in sorted({x for s in state for x in s["diag_kinds"]})},
        "feedback_leak_rate": sum(1 for s in state if s["leak"]) / max(n, 1),
        "feedback_tokens_per_ep": sum(s["feedback_tokens"] for s in state) / max(n, 1),
        "removed_grad_mass": _mgm(state, args.g),
        "R_hint": (lambda v: sum(v) / len(v) if v else None)(
            [s["reward"] for s in state if s["task"].get("rprefix_injected")]),
        "R_no_hint": (lambda v: sum(v) / len(v) if v else None)(
            [s["reward"] for s in state if not s["task"].get("rprefix_injected")]),
        "n_hint": sum(1 for s in state if s["task"].get("rprefix_injected")),
        "recovery_rate": (sum(1 for s in state if s["reward"] > 0 and "err" in s["roles"]) /
                          max(1, sum(1 for s in state if "err" in s["roles"]))),
        "verifier": "qwen_math",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "diag"], default="smoke")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(MSH / "dataset/math_lighteval/train.parquet"))
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rprefix-position", choices=["prompt", "first_tool"], default="prompt")
    ap.add_argument("--hint-kind", choices=["none", "milestone", "code"], default="none",
                    help="work order 2027-01-13 P0-3: hand over a computable intermediate "
                         "quantity instead of prose; injected on even group members")
    ap.add_argument("--dump-traj", type=int, default=0,
                    help="store the first N trajectories verbatim for manual inspection")
    ap.add_argument("--rprefix-frac", type=float, default=0.0,
                    help="inject the first FRAC of the reference solution to even "
                         "group indices (unconditional, never keyed on errors)")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--feedback", choices=["weak", "strong", "e1", "e1lite"], default="weak",
                    help="weak = raw tool output (TACA default); strong = plus diagnostics")
    ap.add_argument("--stop-tags", action="store_true",
                    help="stop at the first </python_code> or </answer> (one action per step)")
    ap.add_argument("--dump-n", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True)

    n_tasks = args.prompts * args.g
    # The computable-hint candidates need a larger pool: only ~25-33% of solutions
    # contain a usable computed intermediate, and every group must carry one, else
    # the hint contrast is diluted by all-clean groups.
    pool = n_tasks * 5 if args.hint_kind != "none" else n_tasks
    tasks = load_tasks(args.data, pool, args.seed)
    tasks = [t for t in tasks for _ in range(args.g)][:n_tasks]
    rprefix_mode = getattr(args, "rprefix_position", "prompt")
    if args.rprefix_frac > 0 and rprefix_mode == "first_tool":
        from scripts.rprefix import build_prefix, leaks_answer, redact_answer
        injected = 0
        new_tasks = []
        for idx, t in enumerate(tasks):
            take = (idx % args.g) % 2 == 0
            pref = build_prefix(t.get("solution", ""), frac=args.rprefix_frac) if take else None
            if pref and leaks_answer(pref, t["ground_truth"]):
                pref = redact_answer(pref, t["ground_truth"])
                if leaks_answer(pref, t["ground_truth"]):
                    pref = None
            if pref:
                injected += 1
            new_tasks.append({**t, "rprefix_injected": bool(pref), "rprefix_text": pref})
        tasks = new_tasks
        print(f"[rprefix/first_tool] injected {injected}/{len(tasks)}", flush=True)
    if args.rprefix_frac > 0 and rprefix_mode == "prompt":
        from scripts.rprefix import (apply_prefix_to_question, build_prefix, leaks_answer,
                                     redact_answer)
        injected = 0
        new_tasks = []
        for idx, t in enumerate(tasks):
            take = (idx % args.g) % 2 == 0          # unconditional, index parity only
            pref = build_prefix(t.get("solution", ""), frac=args.rprefix_frac) if take else None
            if pref and leaks_answer(pref, t["ground_truth"]):
                pref = redact_answer(pref, t["ground_truth"])   # mask the value, keep the text
                if leaks_answer(pref, t["ground_truth"]):
                    pref = None                                 # still dirty -> drop the hint
            if pref:
                injected += 1
                new_tasks.append({**t, "question": apply_prefix_to_question(t["question"], pref),
                                  "rprefix_injected": True, "rprefix_text": pref})
            else:
                new_tasks.append({**t, "rprefix_injected": False, "rprefix_text": None})
        tasks = new_tasks
        print(f"[rprefix] injected {injected}/{len(tasks)}", flush=True)
    if args.hint_kind != "none":
        from scripts.hints_v2 import build_hint
        base = load_tasks(args.data, pool, args.seed)
        keep, groups = [], 0
        for t in base:
            if groups >= args.prompts:
                break
            h = build_hint(args.hint_kind, t)
            if not h:
                continue
            groups += 1
            for j in range(args.g):
                if j % 2 == 0:
                    keep.append({**t, "question": t["question"] + "\n\n" + h,
                                 "rprefix_injected": True, "rprefix_text": h})
                else:
                    keep.append({**t, "rprefix_injected": False, "rprefix_text": None})
        tasks = keep
        print(f"[hint/{args.hint_kind}] filled {groups}/{args.prompts} groups "
              f"from a pool of {len(base)}", flush=True)
    dumps = [] if args.dump_n else None
    state, wall, ntok = run(llm, tok, tasks, args, args.temperature, dumps)
    res = summarise(state, args, wall, ntok)
    res.update({"model": args.model, "max_new": args.max_new, "mode": args.mode,
                "levels": "3-5", "verifier_note": "HF math_verify unavailable offline",
                "episodes": [{"level": s["task"]["level"], "type": s["task"]["type"],
                              "reward": s["reward"], "turns": s["turns"],
                              "tool_calls": s["tool_calls"], "tool_errors": s["tool_errors"],
                              "parse_fail": s["parse_fail"], "roles": s["roles"],
                              "turns_detail": s["turns_detail"],
                              "adv": s["adv"], "answer": s["answer"]} for s in state]})
    if getattr(args, "dump_traj", 0):
        res["trajs"] = [{"injected": bool(s["task"].get("rprefix_injected")),
                         "reward": s["reward"], "turns": len(s["actions"]),
                         "question_head": s["task"]["question"][:400],
                         "question_full": s["task"]["question"],
                         "actions": s["actions"], "roles": s["roles"]}
                        for s in state[:args.dump_traj]]
    if dumps is not None:
        res["dumps"] = dumps
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
