"""BFCL v4 rollout-only probe and diagnostic (work order 2026-12-30, subtasks A/B).

Why a separate file: BFCL differs from SciWorld in three ways that a shared
rollout cannot paper over.

  * the observation is a *list of chat messages*, not a formatted string, so the
    chat template must be applied to the message list (upstream
    rollout_loop.py:95-106 does exactly this);
  * the action is the raw completion -- ``clean_model_output`` strips the
    ``</think>`` prefix inside the env, so there is no ``<action>`` tag to parse;
  * success and "this turn errored" come from executing the call: the env
    appends ``"Error: ..."`` tool messages when a call fails.

Diagnostics used, all read from upstream code rather than re-implemented:
  * parse ok        -> ``default_decode_execute_prompting`` returns a non-empty list
  * env_rejected    -> a tool message added this turn starts with "Error:"
  * hint            -> ``info["is_diverse"] / ["action_guidance"] / ["observation_enrichment"]``,
                       the worker's own draw (exposed by a diagnostic-only patch
                       in envs.py), never guessed from the prompt text

Modes
  probe  4 episodes worth of turns, dumps every trajectory verbatim (subtask A).
  diag   P prompts x G rollouts, nine diagnostics + cost (subtask B).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

MSH = Path(__file__).resolve().parents[3]
REPO = MSH / "third_party/EnvAsScaffold"
BFCL_ROOT = REPO / "agent_system/environments/env_package/bfcl/berkeley_function_call_leaderboard"
SHIM = MSH / "project/msh/scripts/_gymshim"   # classic gym + tree_sitter stubs
for p in (str(SHIM), str(REPO), str(MSH / "project/msh"), str(BFCL_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def build_cfg(env_name, seed, train_batch, val_batch, g, max_steps,
              diverse_mode="balanced", categories=None):
    from omegaconf import OmegaConf
    return OmegaConf.create({
        "env": {"env_name": env_name, "seed": seed, "max_steps": max_steps,
                "rollout": {"n": g},
                "resources_per_worker": {"num_cpus": 0.1},
                "bfcl": {"diverse_mode": diverse_mode, "categories": categories}},
        "data": {"train_batch_size": train_batch, "val_batch_size": val_batch},
    })


def make_envs(cfg):
    from agent_system.environments.env_manager import make_envs as _m
    return _m(cfg)


def gen(llm, prompts, max_new, temperature, top_p=1.0, top_k=50):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k,
                        max_tokens=max_new)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t0
    texts = [o.outputs[0].text for o in outs]
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    return texts, dt, ntok


def decode_ok(text: str) -> bool:
    """Can this reply be turned into a call list, the way the env does it?

    The env first calls ``clean_model_output`` (everything before ``</think>`` is
    dropped, bfcl/env.py:30-43) and only then decodes.  Decoding the raw reply
    instead makes every thinking model look like a parse failure, which is what
    the first probe run measured.
    """
    from bfcl_eval.model_handler.utils import default_decode_execute_prompting
    from agent_system.environments.env_package.bfcl.bfcl.env import clean_model_output
    cleaned = clean_model_output(text)
    try:
        return bool(default_decode_execute_prompting(cleaned, has_tool_call_tag=False))
    except Exception:
        return False


def is_error_result(content) -> bool:
    """Is this tool message an execution/format error?

    BFCL returns ``"Error: ..."`` for exceptions and a JSON object with an
    ``error`` key from the tool shims (e.g. ``{"error": "cat: ... no such file"}``),
    so a plain "Error:" prefix test misses most failures.
    """
    s = str(content).strip()
    if s.startswith("Error"):
        return True
    try:
        import json as _json
        obj = _json.loads(s)
        if isinstance(obj, dict) and ("error" in obj or "Error" in obj):
            return True
    except Exception:
        pass
    return "error" in s.lower() and ("traceback" in s.lower() or s.lower().startswith("{'error"))


def run_episodes(llm, tok, mgr, args, temperature, seed, dumps=None):
    obs, infos = mgr.reset()
    msgs = obs["messages"]                    # list per env of message dicts
    n = len(msgs)
    rec = [{"turns": 0, "parse_fail": 0, "env_rejected": 0, "won": False, "reward": 0.0,
            "roles": [],
            "is_diverse": bool(infos[i].get("is_diverse", False)),
            "action_guidance": bool(infos[i].get("action_guidance", False)),
            "observation_enrichment": bool(infos[i].get("observation_enrichment", False)),
            "task_id": infos[i].get("id")} for i in range(n)]
    active = [True] * n
    total_tok = 0
    for _t in range(args.max_steps):
        cur = [i for i in range(n) if active[i]]
        if not cur:
            break
        prompts = [tok.apply_chat_template(msgs[i], tokenize=False,
                                           add_generation_prompt=True) for i in cur]
        texts, _dt, ntok = gen(llm, prompts, args.max_new, temperature,
                               args.top_p, args.top_k)
        total_tok += ntok
        before = [len(msgs[i]) for i in cur]
        # BFCL requires the full-length action list (same contract as SciWorld).
        # An env that already returned done ignores the action and returns done
        # again (bfcl/env.py:164-167), so a placeholder is safe for those.
        full = [""] * n
        for j, i in enumerate(cur):
            full[i] = texts[j]
        nobs, _rew, dones, infos = mgr.step(full)
        new_msgs = nobs["messages"]
        for j, i in enumerate(cur):
            r = rec[i]
            r["turns"] += 1
            r["parse_fail"] += int(not decode_ok(texts[j]))
            tool_msgs = [mm for mm in new_msgs[i][before[j]:] if mm.get("role") == "tool"]
            rejected_this_turn = any(is_error_result(mm.get("content", ""))
                                     for mm in tool_msgs)
            r["env_rejected"] += int(rejected_this_turn)
            # err / rec roles, same definition as the SciWorld rollout: a turn the
            # env refused is "err"; the turn right after one is "rec".
            r["roles"].append("err" if rejected_this_turn
                              else ("rec" if r["roles"][-1:] == ["err"] else "norm"))
            if dumps is not None and len(dumps) < args.dump_n:
                dumps.append({"task_id": r["task_id"], "turn": r["turns"],
                              "prompt": prompts[j], "completion": texts[j],
                              "tool_results": [mm.get("content") for mm in tool_msgs]})
            if dones[i]:
                r["won"] = bool(infos[i].get("success", infos[i].get("won", False)))
                r["reward"] = 1.0 if r["won"] else 0.0
                active[i] = False
            else:
                msgs[i] = new_msgs[i]
    return rec, total_tok


def role_mean_g(group, role):
    vals = []
    for r in group:
        vals.extend([r["adv"]] * sum(1 for x in r["roles"] if x == role))
    return sum(vals) / len(vals) if vals else None


# --------------------------------------------------------------------- gate
# Work order 2026-12-30c §4 / 2026-12-31 P0-3.  Thresholds live here, not only in
# the report: an implicit "gap > 0" once let a one-episode difference look like
# evidence.
GATE = {
    "mixed_pass": 0.35, "mixed_borderline": 0.25,
    "hint_gap_pass": 0.10, "hint_gap_borderline": 0.05,
    "parse_fail_max": 0.15, "env_rejected_max": 0.40,
    "trigger_pass": 0.30, "trigger_fail": 0.10,
    # BFCL's action_guidance spans every user turn of a trajectory, so
    # hint_turn_frac is structurally ~0.5 and is NOT a health signal here.
    "hint_traj_band": (0.45, 0.55),
}


def compute_gate(res: dict) -> dict:
    mixed = res.get("frac_mixed_groups")
    gap = (res.get("R_train_hint") - res.get("R_train_no_hint")
           if res.get("R_train_hint") is not None and res.get("R_train_no_hint") is not None
           else None)
    trig = res.get("projection_trigger_rate")
    reasons = []
    if res.get("parse_fail_rate", 1.0) >= GATE["parse_fail_max"]:
        reasons.append(f"parse_fail {res['parse_fail_rate']:.3f} >= {GATE['parse_fail_max']}")
    if res.get("env_rejected_rate", 1.0) > GATE["env_rejected_max"]:
        reasons.append(f"env_rejected {res['env_rejected_rate']:.3f} > {GATE['env_rejected_max']}")
    lo, hi = GATE["hint_traj_band"]
    if not (lo <= res.get("hint_traj_frac", 0) <= hi):
        reasons.append(f"hint_traj_frac {res.get('hint_traj_frac'):.3f} outside [{lo},{hi}]")
    pass_mech = ((gap is not None and gap >= GATE["hint_gap_pass"])
                 or (trig is not None and trig >= GATE["trigger_pass"]))
    if mixed is None:
        verdict = "NO_DATA"
    elif (mixed >= GATE["mixed_pass"] and pass_mech and not reasons):
        verdict = "PASS"
    elif (mixed < GATE["mixed_borderline"]
          or (gap is not None and gap < GATE["hint_gap_borderline"]
              and trig is not None and trig < GATE["trigger_fail"])):
        verdict = "FAIL"
    else:
        verdict = "BORDERLINE"
    return {"verdict": verdict, "mixed": mixed, "hint_gap": gap,
            "trigger": trig, "reasons": reasons, "thresholds": GATE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "diag"], default="probe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--env-name", default="bfcl_diversev3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", type=int, default=1)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--train-temperature", type=float, default=1.0)
    ap.add_argument("--eval-temperature", type=float, default=0.4)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--dump-n", type=int, default=0)
    ap.add_argument("--diverse-mode", default="balanced", choices=["balanced", "random"])
    ap.add_argument("--categories", nargs="*", default=["multi_turn_base"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True)

    cfg = build_cfg(args.env_name, args.seed, args.prompts, 1, args.g, args.max_steps,
                    diverse_mode=args.diverse_mode, categories=args.categories)
    mgr, _val = make_envs(cfg)
    dumps = [] if args.dump_n else None
    t0 = time.time()
    try:
        rec, ntok = run_episodes(llm, tok, mgr, args, args.train_temperature,
                                 args.seed, dumps)
    finally:
        mgr.close()
    train_s = time.time() - t0
    turns = sum(r["turns"] for r in rec) or 1

    groups = [rec[i:i + args.g] for i in range(0, len(rec), args.g)]
    degenerate = sum(1 for g in groups if len({r["reward"] for r in g}) == 1)

    # GRPO advantage exactly as the trainer forms it: per group, (R-mu)/sd, 0 if sd==0.
    for g in groups:
        R = [r["reward"] for r in g]
        mu = sum(R) / len(R)
        sd = (sum((x - mu) ** 2 for x in R) / len(R)) ** 0.5
        for r in g:
            r["adv"] = (r["reward"] - mu) / sd if sd > 0 else 0.0

    def role_mean(role, mixed_only=True, only_won=None):
        """Mean advantage of a turn role.

        ``only_won`` is the distinction work order 2026-12-31 (P0-1) demands: a
        recovery turn inside a *failed* rollout getting negative advantage is
        correct credit assignment, not pathology.  Only recovery turns inside
        successful rollouts should be tested against rec >= 0.
        """
        vals = []
        for g in groups:
            if mixed_only and len({r["reward"] for r in g}) == 1:
                continue
            for r in g:
                if only_won is not None and bool(r["reward"] > 0) != only_won:
                    continue
                vals.extend([r["adv"]] * sum(1 for x in r["roles"] if x == role))
        return sum(vals) / len(vals) if vals else None

    def adv_by_hint(want, mixed_only=False):
        vals = []
        for g in groups:
            if mixed_only and len({r["reward"] for r in g}) == 1:
                continue
            vals.extend([r["adv"] for r in g if r["is_diverse"] == want])
        return sum(vals) / len(vals) if vals else None

    # paired within-group hint contrast: only mixed groups have both arms
    paired = []
    for g in groups:
        h = [r["reward"] for r in g if r["is_diverse"]]
        c = [r["reward"] for r in g if not r["is_diverse"]]
        if h and c:
            paired.append(sum(h) / len(h) - sum(c) / len(c))

    # projection trigger rate: a group where A_err>0 or A_rec<0 would fire Bi-RGA step 2
    triggered = 0
    for g in groups:
        aerr = role_mean_g(g, "err")
        arec = role_mean_g(g, "rec")
        if (aerr is not None and aerr > 0) or (arec is not None and arec < 0):
            triggered += 1
    hint = [r for r in rec if r["is_diverse"]]
    nohint = [r for r in rec if not r["is_diverse"]]
    res = {
        "mode": args.mode, "env": args.env_name, "max_new": args.max_new,
        "diverse_mode": args.diverse_mode, "categories": args.categories,
        "n_episodes": len(rec), "n_groups": len(groups),
        "R_train": sum(r["reward"] for r in rec) / max(len(rec), 1),
        "parse_fail_rate": sum(r["parse_fail"] for r in rec) / turns,
        "env_rejected_rate": sum(r["env_rejected"] for r in rec) / turns,
        "hint_traj_frac": len(hint) / max(len(rec), 1),
        "hint_turn_frac": (sum(r["turns"] for r in hint) / turns) if hint else 0.0,
        "R_train_hint": (sum(r["reward"] for r in hint) / len(hint)) if hint else None,
        "R_train_no_hint": (sum(r["reward"] for r in nohint) / len(nohint)) if nohint else None,
        "n_hint_traj": len(hint), "n_nohint_traj": len(nohint),
        "frac_degenerate_groups": degenerate / max(len(groups), 1),
        "frac_mixed_groups": (len(groups) - degenerate) / max(len(groups), 1),
        "A_hint": adv_by_hint(True), "A_no_hint": adv_by_hint(False),
        "A_err": role_mean("err"), "A_rec": role_mean("rec"),
        # P0-1: the only version that can separate "correct negative" from
        # "pathological negative" is the one restricted to successful rollouts.
        "A_err_won": role_mean("err", only_won=True),
        "A_rec_won": role_mean("rec", only_won=True),
        "A_err_lost": role_mean("err", only_won=False),
        "A_rec_lost": role_mean("rec", only_won=False),
        "n_won_traj": sum(1 for r in rec if r["reward"] > 0),
        "paired_hint_gap": (sum(paired) / len(paired)) if paired else None,
        "n_paired_groups": len(paired),
        "projection_trigger_rate": triggered / max(len(groups), 1),
        "hint_uniform_within_group": sum(
            1 for g in groups if len({r["is_diverse"] for r in g}) == 1) / max(len(groups), 1),
        "task_ids_per_group": [[r["task_id"] for r in g] for g in groups][:8],
        "cost": {"train_s": train_s, "gen_tokens": ntok,
                 "tokens_per_s": ntok / train_s if train_s else None,
                 "s_per_episode": train_s / max(len(rec), 1)},
    }
    res["episodes"] = [{"task_id": r["task_id"], "reward": r["reward"],
                        "is_diverse": bool(r["is_diverse"]), "turns": r["turns"],
                        "env_rejected": r["env_rejected"], "roles": r["roles"],
                        "adv": r["adv"]} for r in rec]
    res["gate"] = compute_gate(res)
    if dumps is not None:
        res["dumps"] = dumps
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("dumps", "episodes")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
