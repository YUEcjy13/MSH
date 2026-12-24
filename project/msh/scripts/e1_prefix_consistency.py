"""E1: is the emission barrier prefix-dependent or a product of probabilities?

For each of the 17 repaired states, teacher-force the first k tokens of a* into
the context (k in {0,1,5,20,50}) and measure:

* ``first_token_match`` -- argmax at that position equals the next target token;
* ``exact_match_from_k`` -- greedy decoding reproduces the whole remainder;
* ``nll_remainder`` -- teacher-forced per-token NLL of the remainder;
* ``p_emit_remainder`` -- exp(-NLL sum of the remainder).

If exact_match rises sharply at k=5/20, the failure is prefix dependence (the
perplexity curse); if it stays ~0 at k=50, it is the product of probabilities.

Usage::

    python -m scripts.e1_prefix_consistency \
        --data runs/b2/s3/p0fix_star_only.jsonl \
        --base model/Qwen3-4B-Instruct-2507 \
        --adapter runs/b2/warmstart_adapter_3seed \
        --out runs/b2/s3/e1_prefix_consistency.json --max-length 12288
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--ks", default="0,1,5,20,50")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16,
                                                device_map={"": 0}, local_files_only=True)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=False,
                                          local_files_only=True)
    model.eval()
    model.config.use_cache = True

    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    rows = [json.loads(line) for line in open(a.data) if line.strip()]
    out = {}
    with torch.no_grad():
        for r in rows:
            tid = r["task_id"].split("@")[0]
            msgs = [dict(m) for m in r["messages"][:-1]]
            target = r["messages"][-1]["content"]
            pids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False)
            tids = tok(target, add_special_tokens=False)["input_ids"]
            if len(pids) + len(tids) > a.max_length:
                tail = a.max_length - len(tids)
                pids = pids[: max(0, tail // 3)] + pids[-max(0, tail - tail // 3):]
            per = {}
            for k in ks:
                if k >= len(tids):
                    continue
                ids = torch.tensor([pids + tids[:k]], device="cuda")
                rem = len(tids) - k
                # Teacher forcing needs the remainder *in the input*: with only
                # the prefix there is exactly one valid next-token position and
                # the "NLL" was computed over context positions (40 nats/token).
                ids_force = torch.tensor([pids + tids[:-1]], device="cuda")
                lg = model(input_ids=ids_force, logits_to_keep=rem).logits.float()
                first = int(lg[0, 0].argmax())
                first_match = first == tids[k]
                lp = torch.log_softmax(lg, -1)
                labels = torch.tensor(tids[k:], device="cuda").view(1, -1, 1)
                nll = -lp.gather(-1, labels).sum().item()
                gen = model.generate(input_ids=ids, max_new_tokens=rem, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                got = gen[0, ids.shape[1]:].tolist()
                exact = got == tids[k:]
                per[k] = {
                    "first_token_match": first_match,
                    "exact_match_from_k": bool(exact),
                    "nll_remainder": nll,
                    "nll_per_token": nll / rem,
                    "p_emit_remainder": math.exp(-nll) if nll < 700 else 0.0,
                    "log10_p_emit_remainder": -nll / math.log(10.0),
                }
            out[tid] = per
            print(json.dumps({tid: per}, ensure_ascii=False)[:400], flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"n_states": len(out), "ks": ks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
