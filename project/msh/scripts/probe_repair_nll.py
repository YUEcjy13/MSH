"""Fixed-state probe: NLL of the decisive action under several adapters.

By default this selects the repair-only records (``meta.repair_only``), one per
task, instead of the old hard-coded ``rows[221:]`` slice.  Pass ``--task-ids``
to restrict to the held-out panel used in protocol §5.4.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from scripts.train_sft import SFTDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True,
                    help="comma-separated name=path; use base= for no adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--task-ids", default="",
                    help="comma-separated held-out ids; default = all repair-only rows")
    ap.add_argument("--all-rows", action="store_true",
                    help="probe every row instead of only repair-only records")
    ap.add_argument("--greedy-match", action="store_true",
                    help="also report the argmax match rate and the first divergence "
                         "position, i.e. whether greedy decoding would reproduce the "
                         "action, and p_emit = exp(-nll) (the probability of sampling "
                         "the action verbatim at temperature 1.0)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    if not a.all_rows:
        rows = [r for r in rows if (r.get("meta") or {}).get("repair_only")]
    wanted = {x for x in a.task_ids.split(",") if x}
    if wanted:
        rows = [r for r in rows if r.get("task_id") in wanted]
    seen = set()
    extra = []
    for r in rows:
        if r.get("task_id") not in seen:
            seen.add(r["task_id"]); extra.append(r)
    if not extra:
        raise SystemExit("no repair-only rows selected; check --data / --task-ids")
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = SFTDataset(extra, tok, a.max_length)
    results = {}
    for spec in [x.strip() for x in a.adapters.split(",") if x.strip()]:
        name, _, path = spec.partition("=")
        print("loading", name, path or "(base)")
        model = AutoModelForCausalLM.from_pretrained(
            a.base, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
        if path:
            model = PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True)
        model.eval()
        model.config.use_cache = False
        per = {}
        with torch.no_grad():
            for r, rec in zip(extra, ds):
                ids = rec["input_ids"].unsqueeze(0).to("cuda")
                labels = rec["labels"].unsqueeze(0).to("cuda")
                # Repair-only records put the supervised action at the end.  Do
                # not materialise a [T, vocab] logits tensor for a 12k context:
                # on a 32GB card that alone is >10GB and OOMs.  Keep only the
                # positions needed to predict the supervised suffix.
                sup = labels[0].ne(-100).nonzero(as_tuple=True)[0]
                T = ids.shape[1]
                K = int(sup[0]) if sup.numel() else T
                suffix_ok = K > 0 and bool(labels[0, K:].ne(-100).all())
                try:
                    if suffix_ok:
                        logits = model(input_ids=ids, logits_to_keep=T - K + 1).logits
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = labels[:, K:].contiguous()
                    else:
                        logits = model(input_ids=ids).logits
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = labels[..., 1:].contiguous()
                except TypeError:
                    logits = model(input_ids=ids).logits
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1), ignore_index=-100, reduction="sum")
                n = int(shift_labels.ne(-100).sum())
                entry = {"nll": float(loss), "tokens": n,
                         "nll_per_token": float(loss) / max(n, 1)}
                # Per-token log-probabilities so a later criterion change
                # (literal vs decision tokens) is a 0-GPU reanalysis instead of
                # a full re-run.  logsumexp keeps this to one extra [T,V] pass.
                with torch.no_grad():
                    mask = shift_labels.ne(-100)
                    tgt = shift_labels.clamp_min(0).unsqueeze(-1)
                    target_lp = shift_logits.gather(-1, tgt).squeeze(-1)
                    lse = torch.logsumexp(shift_logits, dim=-1)
                    entry["logprobs"] = (-(lse - target_lp))[mask].tolist()
                # exp(-nll) is the probability of sampling the action verbatim at
                # temperature 1.0; it underflows for long actions, so keep log10 too.
                entry["p_emit"] = math.exp(-float(loss)) if float(loss) < 700 else 0.0
                entry["log10_p_emit"] = -float(loss) / math.log(10.0)
                if a.greedy_match:
                    pred = shift_logits.argmax(-1)
                    mask = shift_labels.ne(-100)
                    hit = (pred == shift_labels) & mask
                    miss = ((pred != shift_labels) & mask).nonzero(as_tuple=True)[0]
                    first_bad = int(miss[0]) if miss.numel() else None
                    entry.update({
                        "argmax_match_rate": int(hit.sum()) / max(n, 1),
                        "first_mismatch": first_bad,
                        # how many supervised tokens greedy decoding reproduces before
                        # it diverges (n when it never does)
                        "prefix_match_tokens": n if first_bad is None else first_bad,
                    })
                per[r["task_id"]] = entry
        results[name] = per
        del model
        torch.cuda.empty_cache()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(json.dumps({k: sum(v["nll_per_token"] for v in d.values()) / len(d)
                      for k, d in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
