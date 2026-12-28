"""M1: multi-turn GRPO on MBPP+ with role-aware advantages.

Arms (advantages only differ):
  vanilla  : A_i = (R_i - mean_G) / sd_G, broadcast to every completion token
  tacaAP   : vanilla + uniform shift on all code tokens so their group mean >= 0
  biStrat  : stratified (intercepted vs clean) shrunken baseline, no projection
  biFull   : biStrat + bilateral projection (err-turn mean <= 0, rec-turn mean >= 0)

Reward: hidden MBPP+ tests after the (optionally gated) attempts.
Roles:  err = attempt whose public gate failed;  rec = attempt right after an err.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from msh.hijack.code_env import MBPP, _explain_asserts, _run_script, load_mbpp

MODEL = "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/model/Qwen3-4B-Instruct-2507"
SPLIT = "splits/mbpp_split.json"


@dataclass
class Turn:
    role: str            # "attempt" | "err" | "rec"
    prompt: str
    completion: str
    ntok: int = 1


@dataclass
class Rollout:
    task: str
    turns: list[Turn] = field(default_factory=list)
    reward: float = 0.0
    intercepted: bool = False
    first_gate_fail: bool = False
    final_success: bool = False
    bare_success: bool = False


def _split_tasks():
    sp = json.load(open(SPLIT))
    tasks = {t.task_id: t for t in load_mbpp(1000, seed=1)}
    return [tasks[i] for i in sp["train"]], [tasks[i] for i in sp["eval"]]


def _sys(task):
    return ("You are a Python expert. Output exactly one ```python code block containing a complete, "
            f"self-contained solution. The required function name is `{task.func_name}`.")


def _prompt(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _generate(model, tok, prompts, seed, max_new=192, chunk=None):
    chunk = chunk or int(os.environ.get("MSH_GEN_CHUNK", "4"))
    random.seed(seed); torch.manual_seed(seed)
    was = model.training; model.eval()
    out = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i:i + chunk], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to("cuda")
        g = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=50,
                           max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        out.extend(tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    if was: model.train()
    return out


def _extract(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    return (m.group(1) if m else (text or "")).strip()


def rollout(model, tok, tasks, g, seed, retries=True, max_attempts=3, sfx=""):
    """Return one Rollout per (task, rollout)."""
    convs = []
    for t in tasks:
        for k in range(g):
            convs.append({"task": t, "msgs": [{"role": "system", "content": _sys(t)},
                                              {"role": "user", "content": t.prompt}],
                          "turns": [], "done": False, "r": Rollout(t.task_id)})
    attempt = 0
    while attempt < max_attempts:
        active = [c for c in convs if not c["done"]]
        if not active:
            break
        prompts = [_prompt(tok, c["msgs"]) for c in active]
        texts = _generate(model, tok, prompts, seed + attempt * 7919)
        if os.environ.get("MSH_DEBUG_TEXT"):
            print("RAW_COMPLETION:", repr(texts[0])[:600], flush=True)
        for ai, (c, text) in enumerate(zip(active, texts)):
            task = c["task"]
            code = _extract(text)
            gate_ok, fb = _run_script(code, _explain_asserts(task.public), task.imports)
            prev_err = c["turns"][-1].role == "err" if c["turns"] else False
            role = "rec" if (prev_err and gate_ok) else ("err" if not gate_ok else "attempt")
            ntok = len(tok(text, add_special_tokens=False)["input_ids"])
            c["turns"].append(Turn(role, prompts[ai], text, ntok))
            c["r"].turns.append(c["turns"][-1])
            if attempt == 0 and not gate_ok:
                c["r"].first_gate_fail = True
            if gate_ok:
                ok, _ = _run_script(code, task.hidden, task.imports)
                c["r"].final_success = ok
                c["r"].reward = 1.0 if ok else 0.0
                if attempt == 0:
                    c["r"].bare_success = ok
                c["done"] = True
            else:
                c["r"].intercepted = True
                if not retries or attempt == max_attempts - 1:
                    c["r"].final_success = False
                    c["r"].reward = 0.0
                    c["done"] = True
                else:
                    c["msgs"] += [{"role": "assistant", "content": text},
                                  {"role": "user", "content": "Public test gate failed:\n" + fb.strip()[-800:]}]
        attempt += 1
    for c in convs:
        if not c["done"]:
            c["r"].reward = 0.0
    return [c["r"] for c in convs]


# ------------------------- advantage transforms -------------------------

def shrunk_baseline(rewards, mu, eta):
    n = len(rewards)
    if n == 0:
        return mu
    return (n * (sum(rewards) / n) + eta * mu) / (n + eta)


def bilateral_shift(values):
    """Uniform shift that makes the mean <= 0 (err) or >= 0 (rec)."""
    if not values:
        return 0.0
    m = sum(values) / len(values)
    return -m if m > 0 else 0.0


def group_advantages(rollouts, arm, eta=2.0):
    """Return per-rollout token weights: list of (A, role_of_turn) per turn is done later.

    We return a dict rollout_index -> {"base": A, "role_shift": {role: shift}}.
    """
    n = len(rollouts)
    g = n
    R = [r.reward for r in rollouts]
    mu = sum(R) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in R) / n) or 1.0
    adv = [(x - mu) / sd for x in R]

    out = [{"A": a, "shift": {"err": 0.0, "rec": 0.0}} for a in adv]

    if arm in ("biStrat", "biFull"):
        inter = [i for i, r in enumerate(rollouts) if r.intercepted]
        clean = [i for i, r in enumerate(rollouts) if not r.intercepted]
        mus = {}
        for name, idx in (("inter", inter), ("clean", clean)):
            rs = [R[i] for i in idx]
            mus[name] = shrunk_baseline(rs, mu, eta)
        for i in range(n):
            base = mus["inter"] if rollouts[i].intercepted else mus["clean"]
            out[i]["A"] = (R[i] - base) / sd

    if arm == "biFull":
        # bilateral projection on token-level advantages within the group
        err_vals, rec_vals = [], []
        for i, r in enumerate(rollouts):
            for t in r.turns:
                if t.role == "err":
                    err_vals.extend([out[i]["A"]] * t.ntok)
                elif t.role == "rec":
                    rec_vals.extend([out[i]["A"]] * t.ntok)
        if err_vals:
            sh = bilateral_shift(err_vals)
            if sh:
                for o in out:
                    o["shift"]["err"] = sh
        if rec_vals:
            sh = bilateral_shift([-v for v in rec_vals])
            if sh:
                for o in out:
                    o["shift"]["rec"] = -sh
        # step 2 only constrains role means; adjust each token by role shift
    if arm == "tacaAP":
        vals = []
        for i, r in enumerate(rollouts):
            for t in r.turns:
                vals.extend([out[i]["A"]] * t.ntok)
        m = sum(vals) / len(vals)
        b = max(-m, 0.0)
        for o in out:
            o["shift"]["attempt"] = b
            o["shift"]["err"] = b
            o["shift"]["rec"] = b
    return out, mu, sd


def token_loss(model, tok, rollouts, advs, mb=None, max_len=1024):
    mb = mb or int(os.environ.get("MSH_TRAIN_MB", "1"))
    total, cnt = 0.0, 0
    for i in range(0, len(rollouts), mb):
        ids, labels, weights = [], [], []
        for r, adv in zip(rollouts[i:i + mb], advs[i:i + mb]):
            A, shift = adv["A"], adv["shift"]
            for t in r.turns:
                pi = tok(t.prompt, add_special_tokens=False)["input_ids"][-max_len:]
                ci = tok(t.completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                ci = ci[:max_len]
                role = t.role
                a = A + shift.get(role, shift.get("attempt", 0.0))
                ids.append(pi + ci)
                labels.append([-100] * len(pi) + ci)
                weights.append([0.0] * len(pi) + [a] * len(ci))
        mx = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), mx), tok.pad_token_id, dtype=torch.long)
        label_ids = torch.full((len(ids), mx), -100, dtype=torch.long)
        w = torch.zeros((len(ids), mx))
        attn = torch.zeros((len(ids), mx), dtype=torch.long)
        for j, (x, y, z) in enumerate(zip(ids, labels, weights)):
            input_ids[j, :len(x)] = torch.tensor(x)
            label_ids[j, :len(y)] = torch.tensor(y)
            w[j, :len(z)] = torch.tensor(z)
            attn[j, :len(x)] = 1
        input_ids, label_ids, w, attn = (x.to("cuda") for x in (input_ids, label_ids, w, attn))
        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits[:, :-1]
        tgt = label_ids[:, 1:]
        lp = torch.log_softmax(logits.float(), -1)
        tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask = (tgt != -100).float() * w[:, 1:]
        loss = -(tok_lp * mask).sum() / mask.abs().sum().clamp(min=1)
        loss.backward()
        total += float(loss.detach()); cnt += 1
    return total / max(1, cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["vanilla", "tacaAP", "biStrat", "biFull"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--eta", type=float, default=2.0)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"
    import os
    dtype = torch.float16 if os.environ.get("MSH_DTYPE") == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype,
                                                 device_map={"": 0}, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             bias="none", task_type="CAUSAL_LM",
                                             target_modules="all-linear"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    train, evalset = _split_tasks()
    evalset = evalset[:args.eval_n]
    rng = random.Random(args.seed)
    metrics = []

    def evaluate(step):
        model.eval()
        scaf = rollout(model, tok, evalset, 1, seed=args.seed * 100 + step, retries=True, sfx="scaf")
        bare = rollout(model, tok, evalset, 1, seed=args.seed * 100 + step, retries=False, sfx="bare")
        R_scaff = sum(r.final_success for r in scaf) / len(scaf)
        R_bare = sum(r.bare_success for r in bare) / len(bare)
        denom = sum(r.first_gate_fail for r in scaf)
        ERR = (sum(r.final_success for r in scaf if r.first_gate_fail) / denom) if denom else None
        model.train()
        return {"step": step, "R_scaff": R_scaff, "R_bare": R_bare, "ERR": ERR,
                "denom_ERR": denom}

    metrics.append(evaluate(0))
    print(json.dumps(metrics[-1]), flush=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=1))
    for step in range(1, args.steps + 1):
        batch = [rng.choice(train) for _ in range(args.prompts_per_step)]
        rs = rollout(model, tok, batch, args.g, seed=args.seed * 10000 + step, retries=True)
        # group by task (consecutive G)
        advs, sigmas, sums = [], [], []
        for i in range(0, len(rs), args.g):
            grp = rs[i:i + args.g]
            a, mu, sd = group_advantages(grp, args.arm, args.eta)
            advs.extend(a); sigmas.append(sd)
            sums.append(sum(x["A"] for x in a))
        model.train()
        opt.zero_grad()
        loss = token_loss(model, tok, rs, advs)
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()
        Aerr, Arec = [], []
        for r, adv in zip(rs, advs):
            for t in r.turns:
                if t.role == "err":
                    Aerr.extend([adv["A"] + adv["shift"].get("err", 0.0)] * t.ntok)
                elif t.role == "rec":
                    Arec.extend([adv["A"] + adv["shift"].get("rec", 0.0)] * t.ntok)
        rec = {"step": step, "loss": loss, "R_train": sum(r.reward for r in rs) / len(rs),
               "A_err": sum(Aerr) / len(Aerr) if Aerr else None,
               "A_rec": sum(Arec) / len(Arec) if Arec else None,
               "sum_A": sum(sums), "grad_norm": gn,
               "q_err": sum(r.intercepted for r in rs) / len(rs)}
        if step % args.eval_every == 0 or step == args.steps:
            rec.update(evaluate(step))
        metrics.append(rec)
        print(json.dumps(rec), flush=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=1))
        if args.pilot and step >= args.steps:
            break
    print("=== mbpp grpo done ===")


if __name__ == "__main__":
    main()
