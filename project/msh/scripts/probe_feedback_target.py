"""G3': did the feedback-KL objective move, and did the behaviour follow? (GPU)

The first-token probe (G1) measured whether the model emits a* -- a target the
feedback KL never aimed at.  The objective is

    KL( pi_theta(.|h, a_<t) || pi_theta(.|h, f, a_<t) )

on the failed action's tokens.  This script measures, for each of the 17
states and each adapter:

* ``kl`` -- the mean token-level KL above (the training loss itself);
* ``nll`` -- the failed action's NLL with and without feedback;
* behaviour transfer -- agreement between the *no-feedback* adapter's argmax
  and the *with-feedback* theta0 argmax at the first target token (and over
  all target tokens).

If ``kl(theta1) >= kl(theta0)`` the training did not reduce its own objective
(a training bug).  If it dropped but agreement did not rise, the objective is
the problem (go to V2).

Usage::

    python -m scripts.probe_feedback_target \
        --data runs/b2/s3/p0fix_forward.jsonl \
        --base model/Qwen3-4B-Instruct-2507 \
        --adapters theta0=.../warmstart_adapter_3seed,feedback=.../feedback_kl_s100 \
        --out runs/b2/s3/p0target.json --max-length 8192
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def build(tok, messages: list[dict], target: str, max_length: int):
    pids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                   enable_thinking=False)
    tids = tok(target, add_special_tokens=False)["input_ids"]
    if len(pids) + len(tids) > max_length:
        tail = max_length - len(tids)
        pids = pids[: max(0, tail // 3)] + pids[-max(0, tail - tail // 3):]
    ids = torch.tensor([pids + tids], device="cuda")
    return ids, len(pids), len(tids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True, help="name=path,... (first is the base arm)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=8192)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    rows = {}
    for line in open(a.data):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["task_id"].endswith("@fail") or r["task_id"].endswith("@fail_fb"):
            rows[r["task_id"]] = r
    states = sorted({k.rsplit("@", 1)[0] for k in rows})
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    results: dict[str, dict] = {}
    specs = [s.split("=", 1) for s in a.adapters.split(",") if s]
    for name, path in specs:
        print("loading", name, path, flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            a.base, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
        if path:
            model = PeftModel.from_pretrained(model, path, is_trainable=False,
                                              local_files_only=True)
        model.eval()
        model.config.use_cache = False
        per = {}
        with torch.no_grad():
            for st in states:
                r0 = rows[st + "@fail"]
                rf = rows[st + "@fail_fb"]
                target = r0["messages"][-1]["content"]
                # no-feedback context = all messages before the target
                ids0, p0, nt = build(tok, r0["messages"][:-1], target, a.max_length)
                idsf, pf, ntf = build(tok, rf["messages"][:-1], target, a.max_length)
                lg0 = model(input_ids=ids0, logits_to_keep=nt + 1).logits[:, :-1].float()
                lgf = model(input_ids=idsf, logits_to_keep=ntf + 1).logits[:, :-1].float()
                lp0 = torch.log_softmax(lg0, -1)
                lpf = torch.log_softmax(lgf, -1)
                # KL(p_nofb || p_fb) per target token
                kl = (lp0.exp() * (lp0 - lpf)).sum(-1).mean().item()
                nll0 = -lp0.gather(-1, ids0[:, -nt:].unsqueeze(-1)).mean().item()
                nllf = -lpf.gather(-1, idsf[:, -ntf:].unsqueeze(-1)).mean().item()
                per[st] = {"kl": kl, "nll_nofb": nll0, "nll_fb": nllf,
                           "first_argmax_nofb": int(lg0[0, 0].argmax()),
                           "first_argmax_fb": int(lgf[0, 0].argmax()),
                           "argmax_nofb": lg0[0].argmax(-1).tolist(),
                           "argmax_fb": lgf[0].argmax(-1).tolist()}
        results[name] = per
        del model
        torch.cuda.empty_cache()

    names = [n for n, _ in specs]
    base = names[0]
    summary = {}
    for name in names:
        per = results[name]
        kl = [v["kl"] for v in per.values()]
        summary[name] = {
            "kl_mean": sum(kl) / len(kl),
            "nll_nofb_mean": sum(v["nll_nofb"] for v in per.values()) / len(per),
            "nll_fb_mean": sum(v["nll_fb"] for v in per.values()) / len(per),
        }
        # agreement with theta0-with-feedback at the first token
        if name != base:
            agree_first = sum(per[s]["first_argmax_nofb"] == results[base][s]["first_argmax_fb"]
                              for s in per) / len(per)
            summary[name]["first_argmax_agree_with_base_fb"] = agree_first
    agree_base = sum(results[base][s]["first_argmax_nofb"] == results[base][s]["first_argmax_fb"]
                     for s in results[base]) / len(results[base])
    summary["baseline_first_argmax_agree_base"] = agree_base

    out = {"summary": summary, "per_state": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
