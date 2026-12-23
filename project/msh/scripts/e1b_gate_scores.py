"""E1b: compare likelihood-based data selectors on the 17 states.

Scores per state:

* ``ell`` -- sequence-level -log pi_theta0(a*);
* ``ppl_tok`` -- ell / L;
* ``ifd`` -- s(A) / s(A|Q), both per-token cross-entropies (2308.12032);
* ``random`` -- fixed random baseline.

s(A|Q) is the per-token NLL of a* given the task prefix (already measured);
s(A) is the per-token NLL of a* with no question/prefix, computed here with one
short forward per state.

Usage::

    python -m scripts.e1b_gate_scores \
        --data runs/b2/s3/p0fix_star_only.jsonl \
        --metrics runs/b2/s3/lr_scan/action_metrics.json \
        --base model/Qwen3-4B-Instruct-2507 \
        --adapter runs/b2/warmstart_adapter_3seed \
        --out runs/b2/s3/e1b_gate_scores.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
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

    m0 = json.load(open(a.metrics))["theta0"]
    rows = [json.loads(line) for line in open(a.data) if line.strip()]
    rng = random.Random(20261223)
    out = {}
    with torch.no_grad():
        for r in rows:
            tid = r["task_id"].split("@")[0]
            target = r["messages"][-1]["content"]
            key = tid + "@star"
            ell = m0[key]["nll"]
            L = m0[key]["tokens"]
            tids = tok(target, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([tids], device="cuda")
            lg = model(input_ids=ids).logits[:, :-1].float()
            lp = torch.log_softmax(lg, -1)
            labels = ids[:, 1:].view(1, -1, 1)
            s_a = -lp.gather(-1, labels).mean().item()
            ppl_tok = ell / L
            out[tid] = {"ell": ell, "tokens": L, "ppl_tok": ppl_tok,
                        "s_A": s_a, "s_A_given_Q": ell / L,
                        "ifd": s_a / ppl_tok if ppl_tok else None,
                        "random": rng.random()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("ell", "tokens", "ppl_tok", "ifd")}
                      for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
