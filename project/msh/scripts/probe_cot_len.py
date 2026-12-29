"""Cheap CoT-closure probe.

Takes the exact chat-templated prompt saved by C1-Diag2 (MSH_DEBUG_FILE), runs
one generation at several token budgets, and reports whether </think> and
<action> appear.  Answers "is 4096 enough" for ~1/40 of a full C1-Diag run,
before committing GPU hours to a rerun.

Usage:
  python -m scripts.probe_cot_len --prompt-file runs/hijack_rl/c1diag2_debug.txt \
      --model /path/to/model --budgets 2048 4096 --n 2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_prompt(path: str) -> str:
    txt = Path(path).read_text()
    start = txt.index("=== FULL PROMPT ===") + len("=== FULL PROMPT ===")
    end = txt.index("=== FULL COMPLETION")
    return txt[start:end].strip("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--n", type=int, default=1, help="samples per budget")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompt = load_prompt(args.prompt_file)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    model.eval()
    enc = tok(prompt, return_tensors="pt").to("cuda")
    rows = []
    for budget in args.budgets:
        for k in range(args.n):
            torch.manual_seed(k)
            kw = dict(max_new_tokens=budget, pad_token_id=tok.pad_token_id)
            if args.greedy:
                kw.update(do_sample=False)
            else:
                kw.update(do_sample=True, temperature=args.temp, top_p=args.top_p,
                          top_k=args.top_k)
            with torch.no_grad():
                g = model.generate(**enc, **kw)
            text = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            closed_think = "</think>" in text
            has_action = bool(re.search(r"<action>(.*?)</action>", text, re.S))
            n_gen = g.shape[1] - enc["input_ids"].shape[1]
            row = {"budget": budget, "sample": k, "gen_tokens": int(n_gen),
                   "closed_think": closed_think, "has_action": has_action,
                   "tail": text[-160:]}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            Path(f"runs/hijack_rl/cot_probe_b{budget}_s{k}.txt").write_text(text)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
