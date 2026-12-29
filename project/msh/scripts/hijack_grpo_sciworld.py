"""P2: multi-turn GRPO on EnvAsScaffold SciWorld with our single-GPU trainer.

Arms are feedback variants: V7 (intra-group consistent) vs V8 (alternating hint).
This is the C1-A pathology probe: 40 steps, 4 prompts x G8, eval 128 every 10.

Requires EnvAsScaffold on PYTHONPATH and `scienceworld` installed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path("/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/third_party/EnvAsScaffold")
sys.path.insert(0, str(REPO))
from agent_system.environments.env_manager import make_envs  # noqa: E402

MODEL = "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/model/Qwen3-4B-Instruct-2507"
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)


def build_cfg(env_name, seed, train_batch, val_batch, g, max_steps):
    return OmegaConf.create({
        "env": {"env_name": env_name, "seed": seed, "max_steps": max_steps,
                "rollout": {"n": g},
                "resources_per_worker": {"num_cpus": 0.1},
                "sciworld": {"generalization_level": 0,
                             "simplifications_preset": "easy",
                             "env_step_limit": max_steps,
                             "meta_think": False}},
        "data": {"train_batch_size": train_batch, "val_batch_size": val_batch},
    })


@torch.no_grad()
def generate(model, tok, prompts, seed, greedy=False, max_new=256, chunk=8):
    random.seed(seed); torch.manual_seed(seed)
    was = model.training; model.eval()
    out = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i:i + chunk], return_tensors="pt", padding=True,
                  truncation=True, max_length=6144).to("cuda")
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        if greedy:
            kw.update(do_sample=False)
        else:
            kw.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=50)
        g = model.generate(**enc, **kw)
        if os.environ.get("MSH_DEBUG_TEXT") and i == 0:
            print("DBG len_in", enc["input_ids"].shape[1], "len_gen", g.shape[1]-enc["input_ids"].shape[1],
                  "gen_ids", g[0, enc["input_ids"].shape[1]:][:10].tolist(),
                  "mask_sum", int(enc["attention_mask"][0].sum()), "tail", repr(prompts[0][-80:]), flush=True)
        out.extend(tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    if was: model.train()
    return out


def parse_action(text):
    m = ACTION_RE.search(text or "")
    if m:
        return m.group(1).strip()
    return (text or "").strip()[-30:]


def rollout(model, tok, manager, seed, max_steps=15, greedy=False, prefix="train"):
    obs, infos = manager.reset()
    obs_text = list(obs["text"])
    n = len(obs_text)
    recs = [{"turns": [], "reward": 0.0, "intercepted": False, "won": False} for _ in range(n)]
    prev_invalid = [False] * n
    active = [True] * n
    for t in range(max_steps):
        if not any(active):
            break
        cur = [i for i in range(n) if active[i]]
        sys_msg = "You are an expert ScienceWorld agent. Reply with exactly one action."
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": sys_msg},
             {"role": "user", "content": obs_text[i] + "\n\nRespond now with exactly one <action>...</action>."}],
            tokenize=False, add_generation_prompt=True) for i in cur]
        texts = generate(model, tok, prompts, seed + t * 7919, greedy=greedy,
                         chunk=8 if model.training else 16)
        if os.environ.get("MSH_DEBUG_TEXT"):
            print("RAW_ACTION:", repr(texts[0])[:300], flush=True)
        actions = [parse_action(x) for x in texts]
        # manager requires full-length action list; for inactive use "wait"
        full_actions = ["wait"] * n
        for j, i in enumerate(cur):
            full_actions[i] = actions[j]
        nobs, rewards, dones, ninfos = manager.step(full_actions)
        for j, i in enumerate(cur):
            poss = ninfos[i].get("possible_actions") or []
            avail = str(ninfos[i].get("available_actions", "")).lower()
            act = actions[j].lower().strip()
            valid = bool(act) and ((act in avail) or any(str(a).lower().strip() == act for a in poss))
            if os.environ.get("MSH_DEBUG_TEXT") and j == 0:
                print("DBG act=", repr(act), "in_avail=", act in avail, "poss0=", poss[:3], flush=True)
            hint = ("[Caution!]" in prompts[j]) or ("[Hint]" in prompts[j])
            role = "err" if not valid else ("rec" if prev_invalid[i] else "norm")
            recs[i]["turns"].append({"prompt": prompts[j], "completion": texts[j],
                                     "role": role, "valid": valid, "hint": hint,
                                     "ntok": len(tok(texts[j], add_special_tokens=False)["input_ids"])})
            if not valid:
                recs[i]["intercepted"] = True
            prev_invalid[i] = not valid
            if dones[i]:
                recs[i]["won"] = bool(ninfos[i].get("won", False))
                recs[i]["reward"] = 1.0 if recs[i]["won"] else 0.0
                active[i] = False
                continue
            obs_text[i] = nobs["text"][i] if isinstance(nobs, dict) else nobs[i]
    for i in range(n):
        if active[i]:
            recs[i]["reward"] = 0.0
    return recs


def token_loss(model, tok, recs, advs, mb=1, max_len=3072):
    total = 0.0
    for i in range(0, len(recs), mb):
        ids, labels, weights = [], [], []
        for r, A in zip(recs[i:i + mb], advs[i:i + mb]):
            for t in r["turns"]:
                pi = tok(t["prompt"], add_special_tokens=False)["input_ids"][-max_len:]
                ci = tok(t["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                ci = ci[:max_len]
                ids.append(pi + ci)
                labels.append([-100] * len(pi) + ci)
                weights.append([0.0] * len(pi) + [A] * len(ci))
        mx = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), mx), tok.pad_token_id, dtype=torch.long)
        label_ids = torch.full((len(ids), mx), -100, dtype=torch.long)
        w = torch.zeros((len(ids), mx)); attn = torch.zeros((len(ids), mx), dtype=torch.long)
        for j, (x, y, z) in enumerate(zip(ids, labels, weights)):
            input_ids[j, :len(x)] = torch.tensor(x)
            label_ids[j, :len(y)] = torch.tensor(y)
            w[j, :len(z)] = torch.tensor(z)
            attn[j, :len(x)] = 1
        input_ids, label_ids, w, attn = (x.to("cuda") for x in (input_ids, label_ids, w, attn))
        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits[:, :-1]; tgt = label_ids[:, 1:]
        lp = torch.log_softmax(logits.float(), -1)
        tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask = (tgt != -100).float() * w[:, 1:]
        loss = -(tok_lp * mask).sum() / mask.abs().sum().clamp(min=1)
        loss.backward()
        total += float(loss.detach())
    return total / max(1, math.ceil(len(recs) / mb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_name", choices=["sciworld_diversev7", "sciworld_diversev8"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"; tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             bias="none", task_type="CAUSAL_LM",
                                             target_modules="all-linear"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    cfg = build_cfg(args.env_name, args.seed, args.prompts_per_step, 1, args.g, args.max_steps)
    train_mgr, _tmp_val = make_envs(cfg)
    _tmp_val.close()
    eval_chunk = 32

    metrics = []
    for step in range(1, args.steps + 1):
        train_mgr.training_step = step
        recs = rollout(model, tok, train_mgr, seed=args.seed * 10000 + step,
                       max_steps=args.max_steps)
        G = args.g
        advs = []
        for i in range(0, len(recs), G):
            grp = recs[i:i + G]
            R = [r["reward"] for r in grp]
            mu = sum(R) / len(R)
            sd = math.sqrt(sum((x - mu) ** 2 for x in R) / len(R)) or 1.0
            advs.extend([(x - mu) / sd for x in R])
        model.train(); opt.zero_grad()
        loss = token_loss(model, tok, recs, advs)
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()

        def mean_role(role):
            vals = []
            for r, A in zip(recs, advs):
                for t in r["turns"]:
                    if t["role"] == role:
                        vals.extend([A] * t["ntok"])
            return sum(vals) / len(vals) if vals else None
        Aerr, Arec = mean_role("err"), mean_role("rec")
        rec = {"step": step, "loss": loss, "R_train": sum(r["reward"] for r in recs) / len(recs),
               "A_err": Aerr, "A_rec": Arec, "A_clean": mean_role("norm"),
               "q_err": sum(1 for r in recs if r["intercepted"]) / len(recs),
               "sum_A": sum(advs), "grad_norm": gn,
               "err_shift_frac": 0.0, "rec_shift_frac": 0.0}
        if step % args.eval_every == 0 or step == args.steps:
            evs = []
            for start in range(0, args.eval_n, eval_chunk):
                n_chunk = min(eval_chunk, args.eval_n - start)
                ccfg = build_cfg("sciworld", args.seed + 1000 + start, 1, n_chunk, 1, args.max_steps)
                tr_c, vm_c = make_envs(ccfg)
                vm_c.training_step = 10 ** 6
                evs.extend(rollout(model, tok, vm_c, seed=args.seed * 100 + step + start,
                                   max_steps=args.max_steps, greedy=True))
                vm_c.close(); tr_c.close()
            rec["eval_R"] = sum(r["reward"] for r in evs) / len(evs)
            rec["eval_q_err"] = sum(1 for r in evs if r["intercepted"]) / len(evs)
        metrics.append(rec)
        print(json.dumps(rec), flush=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=1))
        if args.smoke and step >= args.steps:
            break
    print("=== sciworld grpo done ===")


if __name__ == "__main__":
    main()
