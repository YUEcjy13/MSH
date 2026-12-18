"""Fixed-state probe: NLL of the decisive action under several adapters.

By default this selects the repair-only records (``meta.repair_only``), one per
task, instead of the old hard-coded ``rows[221:]`` slice.  Pass ``--task-ids``
to restrict to the held-out panel used in protocol §5.4.
"""

from __future__ import annotations

import argparse
import json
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
                logits = model(input_ids=ids).logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1), ignore_index=-100, reduction="sum")
                n = int(shift_labels.ne(-100).sum())
                per[r["task_id"]] = {"nll": float(loss), "tokens": n,
                                     "nll_per_token": float(loss) / max(n, 1)}
        results[name] = per
        del model
        torch.cuda.empty_cache()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(json.dumps({k: sum(v["nll_per_token"] for v in d.values()) / len(d)
                      for k, d in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
