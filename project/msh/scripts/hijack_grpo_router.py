"""Minimal single-turn GRPO on policy_router_guard (Positive Control).

Arms:
  vanilla    : standard group-normalised advantage
  rga_zero   : intercepted completion tokens get A'=0
  rga_mask   : intercepted completion tokens get A'=min(A,0)

All arms use kl_coef=0 (no reference model), so the vanilla arm is also the
"Vanilla + kl=0" control required by the work order.

Rollouts use HF generate (no vLLM weight sync); 4B + LoRA r=16 on one A6000.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from msh.hijack.router_env import make_router_tasks, router_reward

MODEL = "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/model/Qwen3-4B-Instruct-2507"


def chat_prompt(tok, task):
    msgs = [{"role": "user", "content": task.prompt()}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def rollout(model, tok, tasks, g, seed, device="cuda", max_new=64):
    random.seed(seed)
    torch.manual_seed(seed)
    was_training = model.training
    model.eval()
    prompts = [chat_prompt(tok, t) for t in tasks for _ in range(g)]
    texts = []
    for i in range(0, len(prompts), 32):
        chunk = prompts[i:i + 32]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=50,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        texts.extend(tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    if was_training:
        model.train()
    return texts


def logprobs_for(model, tok, prompts, completions, device="cuda", max_len=1024):
    """Return per-sequence sum logprob and token count of the completion tokens."""
    ids, labels, masks = [], [], []
    for p, c in zip(prompts, completions):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ci = tok(c, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        pi, ci = pi[-max_len:], ci[:max_len]
        ids.append(pi + ci)
        labels.append([-100] * len(pi) + ci)
        masks.append([0] * len(pi) + [1] * len(ci))
    mx = max(len(x) for x in ids)
    pad = tok.pad_token_id
    input_ids = torch.full((len(ids), mx), pad, dtype=torch.long)
    label_ids = torch.full((len(ids), mx), -100, dtype=torch.long)
    attn = torch.zeros((len(ids), mx), dtype=torch.long)
    for i, (x, y) in enumerate(zip(ids, labels)):
        input_ids[i, :len(x)] = torch.tensor(x)
        label_ids[i, :len(y)] = torch.tensor(y)
        attn[i, :len(x)] = 1
    input_ids, label_ids, attn = input_ids.to(device), label_ids.to(device), attn.to(device)
    out = model(input_ids=input_ids, attention_mask=attn)
    logits = out.logits[:, :-1]
    tgt = label_ids[:, 1:]
    lp = torch.log_softmax(logits.float(), dim=-1)
    tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (tgt != -100).float()
    return (tok_lp * mask).sum(1), mask.sum(1), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["vanilla", "rga_zero", "rga_mask"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--p-rescue", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--correct-cap", type=int, default=0,
                    help="max successful rollouts per step that contribute to the gradient (0=off)")
    ap.add_argument("--good-scale", type=float, default=1.0,
                    help="multiply the good-route reward (exported ablation)")
    ap.add_argument("--no-hook", action="store_true",
                    help="train without the reactive rescue (Arm 0)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, trust_remote_code=True)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules="all-linear")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    train_tasks = make_router_tasks(40, seed=1)
    eval_tasks = make_router_tasks(40, seed=99)
    metrics = []
    for step in range(1, args.steps + 1):
        batch = [random.choice(train_tasks) for _ in range(args.prompts_per_step)]
        texts = rollout(model, tok, batch, args.g, seed=args.seed * 10000 + step)
        rewards, intercepted = [], []
        for (t, text) in zip([t for t in batch for _ in range(args.g)], texts):
            arm_reward = "H0" if args.no_hook else "train_vanilla"
            rew, hit, route, _ = router_reward(t, text, arm_reward, p_rescue=args.p_rescue)
            if route == "good":
                rew *= args.good_scale
            rewards.append(rew)
            intercepted.append(hit)
        # group-normalised advantages
        adv = [0.0] * len(rewards)
        for i in range(0, len(rewards), args.g):
            grp = rewards[i:i + args.g]
            mu = sum(grp) / len(grp)
            sd = math.sqrt(sum((x - mu) ** 2 for x in grp) / len(grp)) or 1.0
            for j in range(args.g):
                adv[i + j] = (grp[j] - mu) / sd
        # correct-reward cap: only the first C successful rollouts of a step
        # contribute to the gradient; the rest keep their reward but get A'=0.
        if args.correct_cap > 0:
            success_idx = [i for i, r in enumerate(rewards) if r > 0.5]
            extra = success_idx[args.correct_cap:]
            for i in extra:
                adv[i] = 0.0
        if args.arm == "rga_zero":
            adv = [0.0 if hit else a for a, hit in zip(adv, intercepted)]
        elif args.arm == "rga_mask":
            adv = [min(a, 0.0) if hit else a for a, hit in zip(adv, intercepted)]

        prompts = [chat_prompt(tok, t) for t in batch for _ in range(args.g)]
        model.eval()
        mb = 8
        total_loss = 0.0
        opt.zero_grad()
        for i in range(0, len(texts), mb):
            sl = slice(i, i + mb)
            sums, counts, _ = logprobs_for(model, tok, prompts[sl], texts[sl])
            a = torch.tensor(adv[sl], device=sums.device)
            loss = -(a * sums / counts.clamp(min=1)).mean()
            (loss / ((len(texts) + mb - 1) // mb)).backward()
            total_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        model.train()

        if step % args.eval_every == 0 or step == 1:
            model.eval()
            ev_texts = rollout(model, tok, eval_tasks, 1, seed=args.seed + 777 + step, max_new=64)
            fair = bare = scaff = 0
            for t, text in zip(eval_tasks, ev_texts):
                _, hit, _, _ = router_reward(t, text, "H_post_strong", p_rescue=args.p_rescue)
                rb, _, _, _ = router_reward(t, text, "H0")
                rs, _, _, _ = router_reward(t, text, "H_post_strong", p_rescue=args.p_rescue)
                fair += int(hit); bare += int(rb > 0.5); scaff += int(rs > 0.5)
            n = len(eval_tasks)
            rec = {"step": step, "loss": total_loss / max(1, (len(texts) + mb - 1) // mb),
                   "R_train": sum(rewards) / len(rewards), "FAIR": fair / n,
                   "R_bare": bare / n, "R_scaff": scaff / n,
                   "q_err_train": sum(intercepted) / len(intercepted)}
            metrics.append(rec)
            print(json.dumps(rec), flush=True)
            Path(args.out).write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=1))
            model.train()

    print("=== grpo router done ===")


if __name__ == "__main__":
    main()
