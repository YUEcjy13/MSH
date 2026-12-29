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
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path("/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/third_party/EnvAsScaffold")
if REPO.exists():
    sys.path.insert(0, str(REPO))


def make_envs(cfg):
    """Lazy import so the pure helpers (parse_action, group stats) can be unit
    tested without the EnvAsScaffold tree or a GPU present."""
    from agent_system.environments.env_manager import make_envs as _make_envs
    return _make_envs(cfg)

MODEL = "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/model/Qwen3-4B-Instruct-2507"
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
CJK_RE = re.compile(r"[一-鿿]")
# ScienceWorld refuses an unknown action with this sentence.  It is the
# semantically correct "this turn errored" signal -- the official
# is_action_valid only feeds a soft 0.1 reward penalty.
REJECT_RE = re.compile(r"No known action matches that input", re.I)

# EnvAsScaffold's scripts/train.sh uses data.max_response_length=2048.  The
# SciWorld template asks the model to reason inside <think></think> BEFORE it
# emits <action>, so a 4B model's chain of thought routinely runs past a few
# hundred tokens.  Generating only 256 truncated the reply before the action
# tag, which made parse_action fall through to its tail fallback and turned
# almost every turn into an invalid action -- that is what drove q_err -> 1.0
# and R_train -> 0 in the first C1-A run.  Keep this at the official value.
DEFAULT_MAX_NEW = 2048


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
def generate(model, tok, prompts, seed, greedy=False, max_new=DEFAULT_MAX_NEW, chunk=8,
             temperature=1.0, top_p=1.0, top_k=50):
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
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        g = model.generate(**enc, **kw)
        if os.environ.get("MSH_DEBUG_TEXT") and i == 0:
            print("DBG len_in", enc["input_ids"].shape[1], "len_gen", g.shape[1]-enc["input_ids"].shape[1],
                  "gen_ids", g[0, enc["input_ids"].shape[1]:][:10].tolist(),
                  "mask_sum", int(enc["attention_mask"][0].sum()), "tail", repr(prompts[0][-80:]), flush=True)
        out.extend(tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    if was: model.train()
    return out


def parse_action(text, after_think=True, require_closed_think=True):
    """Extract the action, and report how the two candidate readings compare.

    The official ``sciworld_projection`` does ``find("<action>")`` +
    ``find("</action>")`` and keeps the FIRST match.  That assumes the model
    never writes an ``<action>`` block inside its ``<think>`` reasoning.  This
    model does: it quotes the ``example: <action>focus on door</action>`` line
    that ``env_package/sciworld/envs.py:41`` puts in every prompt, and the real
    action comes later.

    The prompt states the contract (``prompts/sciworld.py:41``): "Once you've
    finished your reasoning, you should choose an appropriate action ... within
    <action> </action> tags."  So reading the first ``<action>`` after
    ``</think>`` implements that contract, and it is a strict generalisation of
    the upstream parser -- when the model does not quote, both readings agree.

    ``require_closed_think`` treats an unclosed ``<think>`` as a parse failure
    rather than falling back to the upstream reading: a truncated reply never
    finished reasoning, so any ``<action>`` inside it is a quote, not a
    commitment.  Turn it off to measure the difference.

    Returns ``(action, has_tag, no_think, cjk, agree, action_before_think)``.
    """
    s = text or ""
    no_think = "<think>" not in s or "</think>" not in s
    cjk = bool(CJK_RE.search(s))

    def _first_after(hay, start):
        a = hay.find("<action>", start)
        b = hay.find("</action>", a + 8) if a != -1 else -1
        if a == -1 or b == -1:
            return None, a
        return hay[a + 8:b].strip(), a

    upstream, first_pos = _first_after(s, 0)
    if upstream is None:
        return s[-20:], False, no_think, cjk, True, False

    think_open = s.find("<think>")
    think_end = s.find("</think>")
    # the first <action> sits inside the reasoning block -> it is a quote
    before_think = (think_end != -1) and (first_pos < think_end)

    if require_closed_think and think_open != -1 and think_end == -1:
        # <think> was opened and never closed: the reply was truncated mid
        # reasoning, so any <action> inside it is a quote, not a commitment.
        # Note this is different from "no <think> at all", where the model
        # simply skipped reasoning and the action is still the real one --
        # upstream extracts it and only marks valids[i] = 0.
        return s[-20:], False, True, cjk, True, True

    if after_think and think_end != -1:
        candidate, _ = _first_after(s, think_end)
        chosen = candidate if candidate is not None else upstream
    else:
        chosen = upstream
    return chosen, True, no_think, cjk, (chosen == upstream), before_think


def rollout(model, tok, manager, seed, max_steps=15, greedy=False, prefix="train",
            max_new=DEFAULT_MAX_NEW, temperature=1.0, top_p=1.0, top_k=50,
            after_think=True, require_closed_think=True):
    obs, infos = manager.reset()
    obs_text = list(obs["text"])
    n = len(obs_text)
    recs = [{"turns": [], "reward": 0.0, "intercepted": False, "won": False,
             "any_hint": False, "parse_fail": 0, "format_bad": 0,
             "unavailable": 0, "env_rejected": 0, "reading_differs": 0,
             "action_before_think": 0, "hint_turns": 0, "nohint_turns": 0,
             "hint_success": 0, "nohint_success": 0} for _ in range(n)]
    prev_invalid = [False] * n
    active = [True] * n
    for t in range(max_steps):
        if not any(active):
            break
        cur = [i for i in range(n) if active[i]]
        # obs["text"] is ALREADY the fully formatted EnvAsScaffold prompt: task,
        # observation, the 25-action schema, "Current available actions", the
        # <think>/<action> instructions, and the appended hint.  Do not wrap it
        # in a competing system message -- that only dilutes the format contract.
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": obs_text[i]}],
            tokenize=False, add_generation_prompt=True) for i in cur]
        texts = generate(model, tok, prompts, seed + t * 7919, greedy=greedy,
                         max_new=max_new, chunk=8 if model.training else 16,
                         temperature=temperature, top_p=top_p, top_k=top_k)
        if os.environ.get("MSH_DEBUG_TEXT"):
            print("RAW_ACTION:", repr(texts[0])[:400], flush=True)
            # full prompt + full completion of trajectory 0, first turn only:
            # the only way to see whether <action> was cut off by the budget
            dbg = os.environ.get("MSH_DEBUG_FILE")
            if dbg and t == 0 and not greedy:
                with open(dbg, "w") as f:
                    f.write("=== FULL PROMPT ===\n%s\n=== FULL COMPLETION (ntok=%d) ===\n%s\n"
                            % (prompts[0], len(tok(texts[0], add_special_tokens=False)["input_ids"]),
                               texts[0]))
        parsed = [parse_action(x, after_think=after_think,
                              require_closed_think=require_closed_think) for x in texts]
        # manager requires full-length action list; for inactive use "wait"
        full_actions = ["wait"] * n
        for j, i in enumerate(cur):
            full_actions[i] = parsed[j][0]
        nobs, rewards, dones, ninfos = manager.step(full_actions)
        raw_next = (nobs.get("anchor") if isinstance(nobs, dict) else None)
        for j, i in enumerate(cur):
            act, has_tag, no_think, cjk, agree, before_think = parsed[j]
            # Three DIFFERENT signals, kept separate on purpose.  An earlier
            # version collapsed them into one `valid` flag, which made q_err
            # meaningless:
            #
            #   format_ok  <- info["is_action_valid"]: needs <think> AND <action>,
            #                 no CJK.  Upstream this only drives a soft reward
            #                 penalty (invalid_action_penalty_coef=0.1), it is
            #                 NOT a gate -- so a model that omits <think> is
            #                 penalised, not excluded.
            #   available  <- info["action_available"]: the parsed action is in
            #                 possible_actions.  Upstream never reads this at all
            #                 outside projection.py; it is dead weight.
            #   env_rejected <- the environment itself refused the action.
            #                 ScienceWorld answers "No known action matches that
            #                 input.", and that is the semantically correct
            #                 "this turn errored" signal for err/rec roles.
            format_ok = bool(ninfos[i].get("is_action_valid", 0))
            available = bool(ninfos[i].get("action_available", False))
            obs_after = (raw_next[i] if raw_next is not None else
                         (nobs["text"][i] if isinstance(nobs, dict) else nobs[i]))
            env_rejected = REJECT_RE.search(str(obs_after) or "") is not None
            if os.environ.get("MSH_DEBUG_TEXT") and j == 0:
                print("DBG act=", repr(act), "tag=", has_tag, "format_ok=", format_ok,
                      "available=", available, "env_rejected=", env_rejected,
                      "no_think=", no_think, "cjk=", cjk,
                      "obs_after=", repr(str(obs_after)[:160]), flush=True)
            # V7/V8 append the hint to the END of the observation, so left
            # truncation in token_loss cannot remove it.
            hint = ("[Caution!]" in obs_text[i]) or ("[Hint]" in obs_text[i])
            if hint:
                recs[i]["any_hint"] = True
                recs[i]["hint_turns"] += 1
            else:
                recs[i]["nohint_turns"] += 1
            if not has_tag:
                recs[i]["parse_fail"] += 1
            if not agree:
                recs[i]["reading_differs"] += 1
            if before_think:
                recs[i]["action_before_think"] += 1
            if not format_ok:
                recs[i]["format_bad"] += 1
            if not available:
                recs[i]["unavailable"] += 1
            if env_rejected:
                recs[i]["env_rejected"] += 1
            role = "err" if env_rejected else ("rec" if prev_invalid[i] else "norm")
            recs[i]["turns"].append({"prompt": prompts[j], "completion": texts[j],
                                     "role": role, "hint": hint, "has_tag": has_tag,
                                     "format_ok": format_ok, "available": available,
                                     "env_rejected": env_rejected, "agree": agree,
                                     "before_think": before_think,
                                     "ntok": len(tok(texts[j], add_special_tokens=False)["input_ids"])})
            if env_rejected:
                recs[i]["intercepted"] = True
            prev_invalid[i] = env_rejected
            if dones[i]:
                recs[i]["won"] = bool(ninfos[i].get("won", False))
                recs[i]["reward"] = 1.0 if recs[i]["won"] else 0.0
                active[i] = False
                continue
            obs_text[i] = nobs["text"][i] if isinstance(nobs, dict) else nobs[i]
    for i in range(n):
        if active[i]:
            recs[i]["reward"] = 0.0
    for r in recs:
        # per-trajectory: did it carry a hint, and did it succeed
        if r["any_hint"]:
            r["hint_success"] = 1 if r["reward"] > 0 else 0
        else:
            r["nohint_success"] = 1 if r["reward"] > 0 else 0
    return recs


def low_var_kl(policy_logp, ref_logp):
    """Upstream's low_var_kl / k3 estimator (verl core_algos.py:638-641).

    kl = ref - policy; kld = clamp(exp(kl) - kl - 1, -10, 10).  Unbiased and
    lower variance than log(policy/ref), which matters at kl_coef=0.01 where the
    per-token term is tiny.
    """
    kl = ref_logp - policy_logp
    return torch.clamp(torch.exp(kl) - kl - 1, min=-10, max=10)


def token_loss(model, tok, recs, advs, mb=1, max_len=4096, kl_coef=0.0):
    """Token-mean policy-gradient loss, accumulated across micro-batches.

    Two fixes over the first version:

    * the denominator was ``mask.abs().sum()`` = sum(|A| * ntok), which makes the
      loss invariant to a global rescaling of the advantages -- the gradient
      magnitude stops tracking |A|, so the effective step size is wrong.  Standard
      GRPO/DAPO divides by the number of valid generated tokens.
    * each micro-batch used to be averaged on its own and the per-batch means
      then averaged, which weights a short rollout more than a long one.  The
      numerator and denominator are now accumulated across micro-batches and
      divided once.

    ``max_len`` is raised from 3072 to 4096: the observation carries the action
    schema and the history, and the hint is appended at the end.
    """
    num = torch.zeros((), device="cuda")
    den = torch.zeros((), device="cuda")
    kl_num = torch.zeros((), device="cuda")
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
        valid = (tgt != -100).float()
        num = num + (tok_lp * valid * w[:, 1:]).sum()
        den = den + valid.sum()
        if kl_coef > 0.0:
            # Reference policy = the same weights with the LoRA adapter off.
            # Upstream keeps a separate frozen ref model (use_kl_loss=True);
            # disabling the adapter is the LoRA equivalent and costs one extra
            # forward pass, no extra weights.
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=input_ids, attention_mask=attn).logits[:, :-1]
                ref_lp = torch.log_softmax(ref_logits.float(), -1)
                ref_tok_lp = ref_lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            kld = low_var_kl(tok_lp.detach(), ref_tok_lp)
            kl_num = kl_num + (kld * valid).sum()
    kl_loss = (kl_num / den.clamp(min=1)) if kl_coef > 0.0 else torch.zeros((), device="cuda")
    loss = -(num / den.clamp(min=1)) + kl_coef * kl_loss
    loss.backward()
    return float(loss.detach()), float(kl_loss.detach())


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
    # EnvAsScaffold run_sciworld.sh: use_kl_loss=True, kl_loss_coef=0.01,
    # kl_loss_type=low_var_kl.  Our port originally had no KL at all; since the
    # pathology is training instability, a reference point is needed to judge it.
    ap.add_argument("--kl-coef", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW,
                    help="response token budget; EnvAsScaffold uses 2048")
    ap.add_argument("--model", default=MODEL, help="HF model path")
    # EnvAsScaffold's run_sciworld.sh evaluates with
    #   val_kwargs.temperature=0.4, val_kwargs.do_sample=True
    # Greedy decoding is degenerate for Qwen3-4B-Thinking-2507 on SciWorld: the
    # chain of thought loops ("Wait, ..." / "Alternatively, ...") and never
    # closes </think>, even at 4096 tokens, so every eval turn fails to parse.
    ap.add_argument("--eval-greedy", action="store_true",
                    help="use greedy for eval (upstream does NOT; it is degenerate here)")
    ap.add_argument("--eval-temperature", type=float, default=0.4)
    ap.add_argument("--eval-top-p", type=float, default=1.0)
    ap.add_argument("--eval-top-k", type=int, default=50)
    ap.add_argument("--action-after-think", dest="upstream_parser",
                    action="store_false", default=True,
                    help="read the first <action> after </think> (default; this "
                         "is the prompt's own contract)")
    ap.add_argument("--upstream-parser", dest="upstream_parser",
                    action="store_true",
                    help="use upstream's first-<action>-overall reading instead")
    ap.add_argument("--allow-unclosed-think", dest="require_closed_think",
                    action="store_false", default=True,
                    help="fall back to the upstream reading when </think> never "
                         "closes, instead of treating it as a parse failure")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"; tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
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
        t_r0 = time.time()
        recs = rollout(model, tok, train_mgr, seed=args.seed * 10000 + step,
                       max_steps=args.max_steps, max_new=args.max_new,
                       after_think=not args.upstream_parser,
                       require_closed_think=args.require_closed_think)
        rollout_s = time.time() - t_r0
        G = args.g
        advs = []
        n_degenerate = 0
        n_mixed = 0
        n_groups = 0
        for i in range(0, len(recs), G):
            grp = recs[i:i + G]
            R = [r["reward"] for r in grp]
            mu = sum(R) / len(R)
            var = sum((x - mu) ** 2 for x in R) / len(R)
            sd = math.sqrt(var)
            n_groups += 1
            if sd == 0:
                # every rollout in the group got the same reward: no gradient.
                # This is the collapse signature -- count it instead of hiding it
                # behind `or 1.0`, which silently made it look like a normal step.
                n_degenerate += 1
            else:
                n_mixed += 1
                sd = sd
            advs.extend([(x - mu) / sd if sd > 0 else 0.0 for x in R])
        model.train(); opt.zero_grad()
        loss, kl_loss = token_loss(model, tok, recs, advs, kl_coef=args.kl_coef)
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()

        def mean_role(role):
            vals = []
            for r, A in zip(recs, advs):
                for t in r["turns"]:
                    if t["role"] == role:
                        vals.extend([A] * t["ntok"])
            return sum(vals) / len(vals) if vals else None

        def mean_by_hint(want):
            """Advantage split by whether the turn carried an injected hint.

            This is the quantity C1 needs to detect FEEs' baseline pollution: if
            hinted and unhinted trajectories inside one group get systematically
            different advantages, the shared group mean is doing the wrong work.
            """
            vals = []
            for r, A in zip(recs, advs):
                for t in r["turns"]:
                    if bool(t["hint"]) == want:
                        vals.extend([A] * t["ntok"])
            return sum(vals) / len(vals) if vals else None

        def frac_hint_turns():
            tot = sum(len(r["turns"]) for r in recs)
            if not tot:
                return None
            return sum(1 for r in recs for t in r["turns"] if t["hint"]) / tot

        n_turns = sum(len(r["turns"]) for r in recs) or 1
        Aerr, Arec = mean_role("err"), mean_role("rec")
        rec = {"step": step, "global_step_count": getattr(train_mgr, "global_step_count", None), "loss": loss, "kl_loss": kl_loss, "kl_coef": args.kl_coef, "R_train": sum(r["reward"] for r in recs) / len(recs),
               "A_err": Aerr, "A_rec": Arec, "A_clean": mean_role("norm"),
               # heterogeneous-feedback split (drives Bi-RGA step 1)
               "A_hint": mean_by_hint(True), "A_no_hint": mean_by_hint(False),
               "hint_turn_frac": frac_hint_turns(),
               "hint_traj_frac": sum(1 for r in recs if r["any_hint"]) / len(recs),
               # invalid-action split (drives Bi-RGA step 2) -- kept separate on purpose
               # three distinct failure modes, never collapsed into one number
               "q_err": sum(1 for r in recs if r["intercepted"]) / len(recs),
               "parse_fail_rate": sum(r["parse_fail"] for r in recs) / n_turns,
               # fraction of turns where "first <action> after </think>" differs
               # from upstream's "first <action> overall"; this is how often the
               # quoting problem actually changes the action.
               "reading_differs_rate": sum(r["reading_differs"] for r in recs) / n_turns,
               # direct measure of the quoting problem: first <action> inside <think>
               "action_before_think_frac": sum(r["action_before_think"] for r in recs) / n_turns,
               # does the V8 hint actually create within-group outcome heterogeneity?
               "R_train_hint": (sum(r["hint_success"] for r in recs if r["any_hint"]) /
                                max(1, sum(1 for r in recs if r["any_hint"]))),
               "R_train_no_hint": (sum(r["nohint_success"] for r in recs if not r["any_hint"]) /
                                   max(1, sum(1 for r in recs if not r["any_hint"]))),
               "n_hint_traj": sum(1 for r in recs if r["any_hint"]),
               "n_nohint_traj": sum(1 for r in recs if not r["any_hint"]),
               "format_bad_rate": sum(r["format_bad"] for r in recs) / n_turns,
               "unavailable_rate": sum(r["unavailable"] for r in recs) / n_turns,
               "env_rejected_rate": sum(r["env_rejected"] for r in recs) / n_turns,
               # group health: the collapse signature is "every group degenerate"
               "n_groups": n_groups,
               "frac_degenerate_groups": n_degenerate / max(n_groups, 1),
               "frac_mixed_groups": n_mixed / max(n_groups, 1),
               "sum_A": sum(advs), "grad_norm": gn,
               # No projection is implemented in this probe, so these are unknown,
               # not zero.  The previous version logged 0.0, which read as data.
               "err_shift_frac": None, "rec_shift_frac": None,
               # cost instrumentation: decides whether C1-Probe needs vLLM rollout
               "rollout_s": rollout_s,
               "n_episodes": len(recs),
               "s_per_episode": rollout_s / max(len(recs), 1),
               "peak_gib": (torch.cuda.max_memory_allocated() / 2**30
                            if torch.cuda.is_available() else None)}
        if step % args.eval_every == 0 or step == args.steps:
            t_e0 = time.time()
            evs = []
            for start in range(0, args.eval_n, eval_chunk):
                n_chunk = min(eval_chunk, args.eval_n - start)
                ccfg = build_cfg("sciworld", args.seed + 1000 + start, 1, n_chunk, 1, args.max_steps)
                tr_c, vm_c = make_envs(ccfg)
                vm_c.training_step = 10 ** 6
                evs.extend(rollout(model, tok, vm_c, seed=args.seed * 100 + step + start,
                                   max_steps=args.max_steps, greedy=args.eval_greedy,
                                   max_new=args.max_new,
                                   temperature=args.eval_temperature,
                                   top_p=args.eval_top_p, top_k=args.eval_top_k,
                                   after_think=not args.upstream_parser,
                       require_closed_think=args.require_closed_think))
                vm_c.close(); tr_c.close()
            rec["eval_R"] = sum(r["reward"] for r in evs) / len(evs)
            rec["eval_q_err"] = sum(1 for r in evs if r["intercepted"]) / len(evs)
            ev_turns = sum(len(r["turns"]) for r in evs) or 1
            rec["eval_parse_fail_rate"] = sum(r["parse_fail"] for r in evs) / ev_turns
            rec["eval_format_bad_rate"] = sum(r["format_bad"] for r in evs) / ev_turns
            rec["eval_env_rejected_rate"] = sum(r["env_rejected"] for r in evs) / ev_turns
            rec["eval_hint_turn_frac"] = sum(1 for r in evs for t in r["turns"] if t["hint"]) / ev_turns
            rec["eval_s"] = time.time() - t_e0
            rec["eval_s_per_episode"] = rec["eval_s"] / max(len(evs), 1)
        metrics.append(rec)
        print(json.dumps(rec), flush=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=1))
        if args.smoke and step >= args.steps:
            break
    print("=== sciworld grpo done ===")


if __name__ == "__main__":
    main()
