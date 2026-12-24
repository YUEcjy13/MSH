"""P0-5: split per-token NLL into literal vs decision tokens (0 GPU).

Uses the per-token logprobs from ``probe_repair_nll`` on the 33 clean levels.
A token counts as *literal* when it lies inside a Python string literal or is a
bare number in the target code; *decision* tokens are the API names, parameter
names and control-flow keywords outside literals.

Usage::

    python -m scripts.p05_decompose \
        --data runs/b2/s3/per_level_repair_only.jsonl \
        --probs runs/b2/s3/p05_logprobs.json \
        --base model/Qwen3-4B-Instruct-2507 \
        --out runs/b2/s3/p05_decomposition.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

KEYWORDS = {"if", "for", "return", "apis", "import", "from", "def", "with", "in", "not", "and", "or"}


def literal_spans(code: str) -> list[tuple[int, int]]:
    spans = []
    for m in re.finditer(r"(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')", code):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", code):
        spans.append((m.start(), m.end()))
    return spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--probs", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    rows = {json.loads(l)["task_id"]: json.loads(l) for l in open(a.data) if l.strip()}
    probs = json.load(open(a.probs))["theta0"]
    per_level, total = {}, {"literal": 0.0, "decision": 0.0, "other": 0.0}
    for key, rec in rows.items():
        if key not in probs:
            continue
        code = rec["messages"][-1]["content"]
        enc = tok(code, add_special_tokens=False, return_offsets_mapping=True)
        logps = probs[key]["logprobs"]
        spans = literal_spans(code)
        agg = {"literal": 0.0, "decision": 0.0, "other": 0.0}
        n = min(len(logps), len(enc["offset_mapping"]))
        for i in range(n):
            lp = -float(logps[i])
            s, e = enc["offset_mapping"][i]
            txt = tok.decode([enc["input_ids"][i]])
            in_lit = any(s >= a0 and e <= b0 for a0, b0 in spans)
            if in_lit:
                agg["literal"] += lp
            elif txt.strip() in KEYWORDS or re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", txt.strip()):
                agg["decision"] += lp
            else:
                agg["other"] += lp
        per_level[key] = agg
        for k in total:
            total[k] += agg[k]
    s = sum(total.values()) or 1.0
    out = {"total": total, "share": {k: v / s for k, v in total.items()},
           "per_level": per_level}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"share": out["share"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
