"""Five-arm GRPO trainer for the Plan C1 math setting (work order 2027-01-03).

Rollout runs in vLLM through a LoRA adapter that is refreshed every step; the
gradient step runs in HF/PEFT on the very sequences vLLM produced.  Mixing engines
is what makes this affordable: an HF rollout of 16xG8x5 turns costs hours per
step, vLLM does it in about a minute.

Per step:
  1. reset a fresh set of prompts, roll out with the CURRENT adapter
  2. build per-turn records {role, ntok, has_tool_call, ntok_tool}
  3. apply one of the five advantage arms (scripts.birga_advantage)
  4. token-level policy gradient on the completions only (token-mean)
  5. save the updated adapter so the next rollout uses it

Config comes from work order 2027-01-03 §5: lr 1e-6, T=1.0 / top-p=1.0,
one policy epoch per batch, 5 turns, 16xG8, LoRA r16/alpha32, kl_coef 0.0,
token-mean denominator.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

MSH = Path(__file__).resolve().parents[3]
for p in (str(MSH / "third_party/TACA"), str(MSH / "third_party/TACA/agent_system"),
          str(MSH / "project/msh")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_system.environments.informal_math_training.projection import parse_math_action  # noqa: E402
from agent_system.environments.informal_math_training.utils.qwen_math import compute_score  # noqa: E402
from agent_system.environments.prompts.informal_math_training import get_policy_training_prompt  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from scripts.birga_advantage import apply_arm  # noqa: E402
from scripts.feedback import (check_leak, classify_turn_role, e1_lite_hint,  # noqa: E402
                             e1_principle_hint, make_diagnostic)
from scripts.math_probe import (build_prompt, load_tasks, repair_stop_tag,  # noqa: E402
                                strip_pre_think_echo)
from tools.manager import InformalMathToolGroup  # noqa: E402


def rollout(llm, tok, args, lora_req, tasks, temperature=1.0):
    """One rollout pass; returns trajectories with per-turn records."""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temperature, top_p=args.top_p, top_k=50,
                        max_tokens=args.max_new, stop=["</python_code>", "</answer>"],
                        include_stop_str_in_output=True)
    tool = InformalMathToolGroup(log_requests=False,
                                 tool_config={"enable_python_code": True, "python_code_timeout": 30})
    st = [{"task": t, "memory": [], "actions": [], "turns": 0, "done": False,
           "tool_calls": 0, "tool_errors": 0, "parse_fail": 0, "reward": 0.0,
           "gone": [], "texts": []} for t in tasks]
    for _ in range(args.max_steps):
        active = [s for s in st if not s["done"]]
        if not active:
            break
        prompts = [build_prompt(s["task"], s["turns"], s["memory"], args.max_steps) for s in active]
        outs = llm.generate(prompts, sp, lora_request=lora_req) if lora_req else llm.generate(prompts, sp)
        for s, text in zip(active, outs):
            text = repair_stop_tag(text.outputs[0].text)[0]
            s["turns"] += 1
            s["actions"].append(text)
            act, _ = parse_math_action(strip_pre_think_echo(text)[0])
            if act is None or act.name != "python_code" or s["turns"] >= args.max_steps:
                answered = act is not None and act.name == "answer"
                reward = (float(compute_score("".join(s["actions"]), s["task"]["ground_truth"]) > 0)
                          if answered else 0.0)
                # Strong regime (spec v1): a wrong answer with turns left returns a
                # diagnostic and keeps the episode alive; format slips never do.
                if args.feedback in ("strong", "e1", "e1lite") and answered and reward == 0.0 and s["turns"] < args.max_steps:
                    if args.feedback == "e1":
                        out = e1_principle_hint(s["task"].get("type"))
                    elif args.feedback == "e1lite":
                        out = e1_lite_hint(s["task"].get("type"))
                    else:
                        out = make_diagnostic(act.content, s["task"]["ground_truth"], None,
                                              s["turns"], args.max_steps, s["tool_calls"] > 0)
                    if out and out[0] and not check_leak(out[0], s["task"]["ground_truth"]):
                        ntok = len(tok(text, add_special_tokens=False)["input_ids"])
                        s["gone"].append({"role": classify_turn_role(None, True, True, True),
                                          "ntok": ntok, "has_tool_call": False, "ntok_tool": 0,
                                          "prompt": prompts[active.index(s)], "completion": text})
                        s["memory"].append(f"[Action {s['turns']}: '{text}', Observation {s['turns']}: '<diagnostic>{out[0]}</diagnostic>']")
                        continue
                s["done"] = True
                s["reward"] = reward
                ntok = len(tok(text, add_special_tokens=False)["input_ids"])
                role_done = classify_turn_role(None, act is not None,
                                               answered, answered and reward == 0.0)
                s["gone"].append({"role": role_done, "ntok": ntok, "has_tool_call": False,
                                  "ntok_tool": 0, "prompt": prompts[active.index(s)], "completion": text})
                continue
            res = tool.execute_tool("python_code", {"code": act.content})
            ok = int(res.get("score", 0)) == 1
            s["tool_calls"] += 1
            s["tool_errors"] += int(not ok)
            role = "err" if not ok else ("rec" if s["gone"][-1:] and s["gone"][-1]["role"] == "err" else "norm")
            seg = text[text.find("<python_code>"):text.find("</python_code>") + len("</python_code>")]
            s["gone"].append({"role": role,
                              "ntok": len(tok(text, add_special_tokens=False)["input_ids"]),
                              "has_tool_call": True,
                              "ntok_tool": len(tok(seg, add_special_tokens=False)["input_ids"]),
                              "prompt": prompts[active.index(s)], "completion": text})
            obs = str(res.get("text_result", ""))[:4000]
            if args.feedback == "strong" and not ok:
                out = make_diagnostic(None, s["task"]["ground_truth"], res, s["turns"],
                                      args.max_steps, True)
                if out and out[0] and not check_leak(out[0], s["task"]["ground_truth"]):
                    obs += f"\n<diagnostic>{out[0]}</diagnostic>"
            s["memory"].append(f"[Action {s['turns']}: '{text}', Observation {s['turns']}: '{obs}']")
    return [{"reward": s["reward"], "turns": s["gone"],
             "hinted": bool(s["task"].get("rprefix_injected"))} for s in st]


def token_loss(model, tok, rollouts, max_len=3072):
    """Token-mean policy gradient with one backward per turn.

    Holding every turn's graph until the end multiplies the activation footprint
    by the number of turns and OOMs next to the vLLM engine.  The denominator
    (number of completion tokens) is known before the pass, so each turn can be
    backwarded with its 1/den share and released immediately.  The summed
    gradient is identical to the single-shot token-mean objective.
    """
    turns = []
    den = 0
    for r in rollouts:
        for t in r["turns"]:
            ci = tok(t["completion"], add_special_tokens=False)["input_ids"][:max_len]
            if not ci:
                continue
            pi = tok(t["prompt"], add_special_tokens=False)["input_ids"][-max_len:]
            turns.append((pi, ci, t["adv"]))
            den += len(ci)
    if den == 0:
        return 0.0
    total = 0.0
    for pi, ci, adv in turns:
        ids = pi + ci
        labels = [-100] * len(pi) + ci
        inp = torch.tensor([ids], device="cuda")
        lab = torch.tensor([labels], device="cuda")
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp))
        tgt = lab[:, 1:]
        logits = out.logits[:, :-1]
        B, T, _V = logits.shape
        tok_lp = torch.empty(B, T, device=logits.device, dtype=torch.float32)
        for s in range(0, T, 512):
            chunk = logits[:, s:s + 512].float()
            tok_lp[:, s:s + 512] = (chunk.gather(-1, tgt[:, s:s + 512].clamp(min=0).unsqueeze(-1)).squeeze(-1)
                                    - torch.logsumexp(chunk, dim=-1))
        del out, logits
        valid = (tgt != -100).float()
        num_t = (tok_lp * valid).sum()
        loss_t = -(num_t * adv / den)
        loss_t.backward()
        total += float(loss_t.detach())
        del tok_lp, valid, loss_t
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/seu_nvme/ogai/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--arm", required=True,
                    choices=["vanilla", "tacaAP", "biGroup", "biTraj", "scaleMatched",
                             "biStrat", "biFull"])
    ap.add_argument("--scale-gamma", type=float, default=None,
                    help="pre-registered constant for scaleMatched (gamma_ref = 1 - TIM_ref); "
                         "required for the 6-arm table, see work order 2027-01-11 §2.1")
    ap.add_argument("--rprefix-frac", type=float, default=0.0,
                    help="fraction of the reference solution injected into the prompt of "
                         "even-indexed group members (0 = off)")
    ap.add_argument("--rprefix-position", choices=["prompt"], default="prompt")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--max-seqs", type=int, default=64,
                    help="cap concurrent sequences so the KV cache is not thrashed")
    ap.add_argument("--feedback", choices=["weak", "strong", "e1", "e1lite"], default="weak")
    ap.add_argument("--resume-from", default=None,
                    help="adapter dir to continue training from (step-60 checkpoint)")
    ap.add_argument("--start-step", type=int, default=1,
                    help="first step index when resuming (keeps the schedule aligned)")
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="save an adapter snapshot every N steps (0 = only final)")
    ap.add_argument("--ckpt", default="runs/hijack_rl/p2_ckpt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.arm == "scaleMatched" and args.scale_gamma is None:
        # Work order 2027-01-11 §2.1: the control must not read the treatment arm.
        raise SystemExit("scaleMatched needs --scale-gamma (pre-registered constant)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                              device_map={"": 0}, trust_remote_code=True)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    if args.resume_from:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, args.resume_from, is_trainable=True)
        print(f"[resume] adapter from {args.resume_from}", flush=True)
    else:
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                bias="none", task_type="CAUSAL_LM",
                                                target_modules="all-linear"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    ckpt = Path(args.ckpt) / args.arm
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=16384,
              gpu_memory_utilization=args.gpu_mem, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True,
              enable_lora=True, max_lora_rank=16, max_num_seqs=args.max_seqs)

    tasks_all = load_tasks(str(MSH / "dataset/math_lighteval/train.parquet"),
                           args.prompts * 64, seed=args.seed)
    metrics, adapter_id = [], 0
    for step in range(args.start_step, args.steps + 1):
        t0 = time.time()
        chunk = tasks_all[((step - 1) * args.prompts) % max(1, len(tasks_all) - args.prompts):][:args.prompts]
        if len(chunk) < args.prompts:
            chunk = tasks_all[:args.prompts]
        # Each prompt is rolled out G times; the group is what GRPO normalises over.
        # R-Prefix (prompt position) is injected *after* the expansion, so the hint is
        # a within-group contrast (even copies get it, odd do not) -- injecting at
        # load time would make the hint group-constant and module 1 a no-op.
        if args.rprefix_frac > 0:
            from scripts.rprefix import (apply_prefix_to_question, build_prefix,
                                         leaks_answer, redact_answer)
            expanded = []
            for t in chunk:
                pref = build_prefix(t.get("solution", ""), frac=args.rprefix_frac)
                if pref and leaks_answer(pref, t["ground_truth"]):
                    pref = redact_answer(pref, t["ground_truth"])   # mask, keep text
                    if leaks_answer(pref, t["ground_truth"]):
                        pref = None                                 # still dirty -> drop
                for j in range(args.g):
                    if pref and j % 2 == 0:
                        expanded.append({**t, "rprefix_injected": True, "rprefix_text": pref,
                                         "question": apply_prefix_to_question(t["question"], pref)})
                    else:
                        expanded.append({**t, "rprefix_injected": False})
            chunk = expanded
        else:
            chunk = [t for t in chunk for _ in range(args.g)][:args.prompts * args.g]
        lora = LoRARequest(f"{args.arm}{adapter_id}", adapter_id, str(ckpt))
        roll = rollout(llm, tok, args, lora, chunk)
        info = apply_arm(roll, args.g, args.arm, scale_gamma=args.scale_gamma)
        model.train(); opt.zero_grad()
        loss = token_loss(model, tok, roll)
        if not (loss == loss) or abs(loss) == float("inf"):
            raise SystemExit(f"non-finite loss at step {step}: {loss}")
        gn = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()
        model.save_pretrained(ckpt)
        if args.snapshot_every and step % args.snapshot_every == 0:
            snap = ckpt / f"step{step}"
            model.save_pretrained(snap)
        adapter_id += 1
        turns = [t for r in roll for t in r["turns"]]
        # Work order 2027-01-09 P0-3: ERR = success among trajectories whose FIRST
        # turn was refused by the environment; denom_ERR is that population.
        first_err = [r for r in roll if r["turns"] and r["turns"][0]["role"] == "err"]
        n_first_err = len(first_err)
        n_first_err_won = sum(1 for r in first_err if r["reward"] > 0)
        rec = {"step": step, "loss": loss, "grad_norm": gn,
               "denom_ERR": n_first_err,
               "ERR": (n_first_err_won / n_first_err) if n_first_err else None,
               "R": sum(r["reward"] for r in roll) / len(roll),
               "n_turns": len(turns),
               "err_turns": sum(1 for t in turns if t["role"] == "err"),
               "rec_turns": sum(1 for t in turns if t["role"] == "rec"),
               "frac_degenerate_groups": sum(
                   1 for i in range(0, len(roll), args.g)
                   if len({r["reward"] for r in roll[i:i + args.g]}) == 1) / max(1, len(roll) // args.g),
               "gamma": info.get("gamma"), "gamma_fixed": info.get("gamma_fixed", None),
               "removed_grad_mass": info.get("removed_mass_share"),
               # dual-axis (work order 2027-01-11 Step 1): one yardstick, A^van
               "MGM_sign": info.get("MGM_sign"), "MGM_mag": info.get("MGM_mag"),
               "TIM": info.get("TIM"),
               "dA_clean_assist": info.get("dA_clean_assist"),
               "dA_clean_final": info.get("dA_clean_final"),
               "n_clean_success": info.get("n_clean_success"),
               "R_hint": (sum(r["reward"] for r in roll if r.get("hinted"))
                          / max(1, sum(1 for r in roll if r.get("hinted")))),
               "R_no_hint": (sum(r["reward"] for r in roll if not r.get("hinted"))
                             / max(1, sum(1 for r in roll if not r.get("hinted")))),
               "n_hint": sum(1 for r in roll if r.get("hinted")),
               "s_per_step": time.time() - t0, "adapter_id": adapter_id}
        metrics.append(rec)
        print(json.dumps(rec), flush=True)
        Path(args.out).write_text(json.dumps({"arm": args.arm, "args": vars(args),
                                              "metrics": metrics}, indent=1))
    model.save_pretrained(ckpt)
    torch.save({"optimizer": opt.state_dict()}, ckpt / "optimizer.pt")
    print("=== trainer done ===")


if __name__ == "__main__":
    main()
