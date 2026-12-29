"""vLLM rollout-only diagnostic for SciWorld / EnvAsScaffold (work order 2026-12-29f, Step 2).

No training, no advantages, no loss: this only rolls out the policy and measures.

Modes
-----
cot   2a + 2b.  One generation per task (default 40 tasks, temp 1.0), budget 4096.
      From a single 4096-token sample we can read off the closure rate at any
      smaller budget by looking at where </think> and <action> actually land, so
      we do not pay for three separate sweeps.  Reports the token-position
      distribution of </think> and <action>, closure rates @1024/@2048/@4096,
      and vLLM throughput (tokens/s, prompts/s, peak GPU memory).

diag  2c.  Multi-turn rollouts of the real env with the budget chosen by `cot`,
      reporting the same eight diagnostics as the GRPO trainer
      (parse_fail / env_rejected / format_bad / unavailable / hint_turn_frac /
      degenerate groups / eval_R / cost).

Why a separate file: the trainer's `rollout()` is tied to HF `generate` (one
process, LoRA, gradients).  vLLM is an in-process engine here, and mixing it
with a training loop would mean two copies of the model on one card.

Usage:
  python -m scripts.sci_vllm_diag --mode cot  --n-tasks 40 --max-new 4096 \
      --model $MSH/model/Qwen3-4B-Thinking-2507 --out runs/hijack_rl/vllm_cot.json
  python -m scripts.sci_vllm_diag --mode diag --prompts 4 --g 8 --max-new 2048 \
      --model ... --out runs/hijack_rl/vllm_diag.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

MSH = Path(__file__).resolve().parents[3]
REPO = MSH / "third_party/EnvAsScaffold"
if (REPO / "agent_system").exists():
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(MSH / "project/msh"))

# Reuse the trainer's env construction and action parsing so both paths agree on
# what "valid", "hinted" and "rejected" mean.
from scripts.hijack_grpo_sciworld import REJECT_RE, build_cfg, make_envs, parse_action  # noqa: E402


def token_positions(tok, text: str) -> dict:
    """Char offsets of </think> and <action> -> token indices (approximate ±1)."""
    out = {"think_end_tok": None, "action_tok": None, "ntok": len(tok(text, add_special_tokens=False)["input_ids"])}
    for key, marker in (("think_end_tok", "</think>"), ("action_tok", "<action>")):
        i = text.find(marker)
        if i >= 0:
            out[key] = len(tok(text[:i], add_special_tokens=False)["input_ids"])
    return out


def build_llm(args):
    from vllm import LLM
    return LLM(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
               gpu_memory_utilization=args.gpu_mem, enforce_eager=False,
               trust_remote_code=True, disable_log_stats=True)


def gen(llm, prompts, args, temperature):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_new)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t0
    texts = [o.outputs[0].text for o in outs]
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    return texts, dt, ntok


def mode_cot(llm, args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = build_cfg(args.env_name, args.seed, args.n_tasks, 1, 1, args.max_steps)
    mgr, _val = make_envs(cfg)
    try:
        obs, _infos = mgr.reset()
        prompts = [tok.apply_chat_template([{"role": "user", "content": t}],
                                           tokenize=False, add_generation_prompt=True)
                   for t in obs["text"]]
        texts, dt, ntok = gen(llm, prompts, args, args.train_temperature)
        rows = []
        for p, t in zip(obs["text"], texts):
            pos = token_positions(tok, t)
            pos["closed_think"] = pos["think_end_tok"] is not None
            pos["has_action"] = pos["action_tok"] is not None
            pos["task"] = p.split("Your current task is:")[-1].split("\n")[0].strip()[:120]
            rows.append(pos)
    finally:
        mgr.close()

    def rate(key, budget):
        vals = [r[key] for r in rows if r[key] is not None]
        return (sum(1 for v in vals if v <= budget) / len(rows)) if rows else None

    def quant(key, q):
        vals = sorted(r[key] for r in rows if r[key] is not None)
        if not vals:
            return None
        k = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
        return vals[k]

    res = {
        "mode": "cot", "model": args.model, "n_tasks": len(rows), "max_new": args.max_new,
        "sampling": {"temperature": args.train_temperature, "top_p": args.top_p, "top_k": args.top_k},
        "closure": {b: {"think_closed": rate("think_end_tok", b), "action_emitted": rate("action_tok", b)}
                    for b in (512, 1024, 2048, 4096)},
        "think_end_tok": {f"p{int(q*100)}": quant("think_end_tok", q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "action_tok": {f"p{int(q*100)}": quant("action_tok", q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "throughput": {"wall_s": dt, "gen_tokens": ntok, "tokens_per_s": ntok / dt if dt else None,
                       "prompts_per_s": len(prompts) / dt if dt else None,
                       "overall_closure": sum(r["closed_think"] for r in rows) / max(len(rows), 1),
                       "overall_action": sum(r["has_action"] for r in rows) / max(len(rows), 1)},
        "rows": rows,
    }
    if args.dump_n:
        dumped = []
        for i in range(min(args.dump_n, len(prompts))):
            dumped.append({"task": rows[i]["task"], "prompt": prompts[i], "completion": texts[i]})
        res["dumps"] = dumped
    return res


def mode_diag(llm, args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = build_cfg(args.env_name, args.seed, args.prompts, 1, args.g, args.max_steps)
    mgr, _val = make_envs(cfg)
    t_start = time.time()
    try:
        obs, _ = mgr.reset()
        obs_text = list(obs["text"])
        n = len(obs_text)
        recs = [{"turns": 0, "reward": 0.0, "won": False, "parse_fail": 0, "format_bad": 0,
                 "unavailable": 0, "env_rejected": 0, "hint": 0, "reading_differs": 0,
                 "before_think": 0, "any_hint": False,
                 "hint_success": 0, "nohint_success": 0} for _ in range(n)]
        active = [True] * n
        for t in range(args.max_steps):
            cur = [i for i in range(n) if active[i]]
            if not cur:
                break
            prompts = [tok.apply_chat_template([{"role": "user", "content": obs_text[i]}],
                                               tokenize=False, add_generation_prompt=True) for i in cur]
            texts, _dt, _ntok = gen(llm, prompts, args, args.train_temperature)
            parsed = [parse_action(x, after_think=not args.upstream_parser,
                                   require_closed_think=args.require_closed_think)
                      for x in texts]
            full = ["wait"] * n
            for j, i in enumerate(cur):
                full[i] = parsed[j][0]
            nobs, _rew, dones, infos = mgr.step(full)
            anchor = nobs.get("anchor") if isinstance(nobs, dict) else None
            for j, i in enumerate(cur):
                act, has_tag, no_think, cjk, agree, before_think = parsed[j]
                obs_after = anchor[i] if anchor is not None else (anchor if isinstance(anchor, str) else "")
                rejected = REJECT_RE.search(str(obs_after) or "") is not None
                hint = ("[Caution!]" in obs_text[i]) or ("[Hint]" in obs_text[i])
                r = recs[i]
                r["turns"] += 1
                r["parse_fail"] += int(not has_tag)
                r["format_bad"] += int(not bool(infos[i].get("is_action_valid", 0)))
                r["unavailable"] += int(not bool(infos[i].get("action_available", False)))
                r["env_rejected"] += int(rejected)
                r["hint"] += int(hint)
                r["reading_differs"] += int(not agree)
                r["before_think"] += int(before_think)
                if hint:
                    r["any_hint"] = True
                if dones[i]:
                    r["won"] = bool(infos[i].get("won", False))
                    r["reward"] = 1.0 if r["won"] else 0.0
                    active[i] = False
                    continue
                obs_text[i] = nobs["text"][i]
    finally:
        mgr.close()
    for r in recs:
        if r["any_hint"]:
            r["hint_success"] = 1 if r["reward"] > 0 else 0
        else:
            r["nohint_success"] = 1 if r["reward"] > 0 else 0
    train_s = time.time() - t_start
    turns = sum(r["turns"] for r in recs) or 1

    # Evaluation pass at upstream's val sampling (temperature 0.4, do_sample).
    cfg_e = build_cfg(args.env_name, args.seed + 999, args.eval_n, 1, 1, args.max_steps)
    mgr_e, _v = make_envs(cfg_e)
    t_e0 = time.time()
    try:
        obs, _ = mgr_e.reset()
        obs_text = list(obs["text"])
        n = len(obs_text)
        won = [False] * n
        active = [True] * n
        ev_parse = 0
        ev_turns = 0
        for t in range(args.max_steps):
            cur = [i for i in range(n) if active[i]]
            if not cur:
                break
            prompts = [tok.apply_chat_template([{"role": "user", "content": obs_text[i]}],
                                               tokenize=False, add_generation_prompt=True) for i in cur]
            texts, _dt, _ntok = gen(llm, prompts, args, args.eval_temperature)
            parsed = [parse_action(x, after_think=not args.upstream_parser,
                                   require_closed_think=args.require_closed_think)
                      for x in texts]
            full = ["wait"] * n
            for j, i in enumerate(cur):
                full[i] = parsed[j][0]
            nobs, _rew, dones, infos = mgr_e.step(full)
            for j, i in enumerate(cur):
                ev_turns += 1
                ev_parse += int(not parsed[j][1])
                if dones[i]:
                    won[i] = bool(infos[i].get("won", False))
                    active[i] = False
                    continue
                obs_text[i] = nobs["text"][i]
    finally:
        mgr_e.close()
    eval_s = time.time() - t_e0

    groups = [recs[i:i + args.g] for i in range(0, len(recs), args.g)]
    degenerate = sum(1 for g in groups if len({r["reward"] for r in g}) == 1)
    mixed = len(groups) - degenerate
    return {
        "mode": "diag", "model": args.model, "max_new": args.max_new,
        "sampling": {"train_temperature": args.train_temperature,
                     "eval_temperature": args.eval_temperature,
                     "top_p": args.top_p, "top_k": args.top_k},
        "n_episodes": len(recs), "n_groups": len(groups),
        "R_train": sum(r["reward"] for r in recs) / max(len(recs), 1),
        "parse_fail_rate": sum(r["parse_fail"] for r in recs) / turns,
        "format_bad_rate": sum(r["format_bad"] for r in recs) / turns,
        "unavailable_rate": sum(r["unavailable"] for r in recs) / turns,
        "env_rejected_rate": sum(r["env_rejected"] for r in recs) / turns,
        "q_err": sum(1 for r in recs if r["env_rejected"]) / max(len(recs), 1),
        "hint_turn_frac": sum(r["hint"] for r in recs) / turns,
        "action_before_think_frac": sum(r["before_think"] for r in recs) / turns,
        "reading_differs_rate": sum(r["reading_differs"] for r in recs) / turns,
        "R_train_hint": (sum(r["hint_success"] for r in recs if r["any_hint"]) /
                         max(1, sum(1 for r in recs if r["any_hint"]))),
        "R_train_no_hint": (sum(r["nohint_success"] for r in recs if not r["any_hint"]) /
                            max(1, sum(1 for r in recs if not r["any_hint"]))),
        "n_hint_traj": sum(1 for r in recs if r["any_hint"]),
        "n_nohint_traj": sum(1 for r in recs if not r["any_hint"]),
        "frac_degenerate_groups": degenerate / max(len(groups), 1),
        "frac_mixed_groups": mixed / max(len(groups), 1),
        "eval_R": sum(won) / max(len(won), 1), "eval_n": len(won),
        "eval_parse_fail_rate": ev_parse / max(ev_turns, 1),
        "cost": {"train_s": train_s, "eval_s": eval_s,
                 "s_per_episode_train": train_s / max(len(recs), 1),
                 "peak_gib": _peak_gib()},
    }


def _peak_gib():
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cot", "diag"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--env-name", default="sciworld_diversev8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--n-tasks", type=int, default=40, help="cot mode: distinct tasks")
    ap.add_argument("--prompts", type=int, default=4, help="diag mode: distinct prompts")
    ap.add_argument("--g", type=int, default=8, help="diag mode: rollouts per prompt")
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--train-temperature", type=float, default=1.0)
    ap.add_argument("--eval-temperature", type=float, default=0.4)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--dtype", default="bfloat16", help="fp16 on V100 (no bf16 support)")
    ap.add_argument("--upstream-parser", action="store_true",
                    help="use upstream's first-<action>-overall reading")
    ap.add_argument("--allow-unclosed-think", dest="require_closed_think",
                    action="store_false", default=True,
                    help="fall back to upstream when </think> never closes")
    ap.add_argument("--dump-n", type=int, default=0,
                    help="cot mode: store the first N full prompt/completion pairs verbatim")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    llm = build_llm(args)
    res = mode_cot(llm, args) if args.mode == "cot" else mode_diag(llm, args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
