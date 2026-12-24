"""P0-1: recompute the A1 phase statistics with the required reporting rules.

* task-clustered Wilson/bootstrap CIs (124 tasks, not 315 independent rows);
* quantiles of ell and ell_K and a tau scan;
* candidates with zero decision tokens, re-reported after dropping them;
* missing-task distribution;
* the unused greedy-match fields and a logprob-concentration analysis;
* the smallest A1 ell and its gap to the three emittable actions.

Usage::

    python -m scripts.a1_report \
        --data runs/b2/s3/a1_candidates.jsonl \
        --probs runs/b2/s3/a1_logprobs.json \
        --summary runs/b2/s3/a1_summary.json \
        --base model/Qwen3-4B-Instruct-2507 \
        --out runs/b2/s3/a1_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
from pathlib import Path

KEYWORDS = {"if", "for", "return", "apis", "import", "from", "def", "with", "in", "not", "and", "or"}


def literal_spans(code):
    spans = []
    for m in re.finditer(r"(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')", code):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", code):
        spans.append((m.start(), m.end()))
    return spans


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def quantiles(v):
    v = sorted(v)
    def q(p):
        return v[min(len(v) - 1, int(p * (len(v) - 1)))]
    return {k: q(p) for k, p in [("min", 0), ("p10", .1), ("p25", .25), ("p50", .5),
                                 ("p75", .75), ("p90", .9), ("max", 1)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--probs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    rows = {json.loads(l)["task_id"]: json.loads(l) for l in open(a.data) if l.strip()}
    probs = json.load(open(a.probs))["theta0"]
    summary = json.load(open(a.summary))

    recs = []
    for key, r in rows.items():
        if key not in probs:
            continue
        code = r["messages"][-1]["content"]
        enc = tok(code, add_special_tokens=False, return_offsets_mapping=True)
        logps = probs[key]["logprobs"]
        spans = literal_spans(code)
        ell_k, k_tok = 0.0, 0
        n = min(len(logps), len(enc["offset_mapping"]))
        for i in range(n):
            s, e = enc["offset_mapping"][i]
            txt = tok.decode([enc["input_ids"][i]]).strip()
            if any(s >= a0 and e <= b0 for a0, b0 in spans):
                continue
            if txt in KEYWORDS or re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", txt):
                ell_k += -float(logps[i])
                k_tok += 1
        ell = probs[key]["nll"]
        top3 = sum(sorted((-float(x) for x in logps), reverse=True)[:3])
        recs.append({"key": key, "task": key.split("@")[0], "ell": ell,
                     "ell_k": ell_k, "k_tok": k_tok, "tokens": probs[key]["tokens"],
                     "first_mismatch": probs[key].get("first_mismatch"),
                     "argmax_match_rate": probs[key].get("argmax_match_rate"),
                     "prefix_match_tokens": probs[key].get("prefix_match_tokens"),
                     "worst3_share": top3 / ell if ell else 0.0,
                     "n_p_lt_01": sum(1 for x in logps if -x > math.log(100)),
                     "n_p_lt_001": sum(1 for x in logps if -x > math.log(1000))})

    out = {"n_rows": len(recs), "n_tasks": len({r["task"] for r in recs})}
    for name, key in [("ell", "ell"), ("ell_k", "ell_k")]:
        vals = [r[key] for r in recs]
        out[name] = {"quantiles": quantiles(vals),
                     "tau_scan": {str(t): sum(v > -math.log(t) for v in vals) / len(vals)
                                  for t in (0.1, 0.01, 1e-3, 1e-4)}}
    nz = [r for r in recs if r["k_tok"] > 0]
    out["k_tok_zero"] = len(recs) - len(nz)
    out["ell_k_gt_thr_excl_zero"] = (sum(r["ell_k"] > 6.91 for r in nz) / len(nz),
                                     wilson(sum(r["ell_k"] > 6.91 for r in nz), len(nz)))
    # task-clustered proportion + bootstrap
    by_task = {}
    for r in recs:
        by_task.setdefault(r["task"], []).append(r)
    task_hit = [t for t, rs in by_task.items() if any(x["ell"] > 6.91 for x in rs)]
    task_hit_k = [t for t, rs in by_task.items() if any(x["ell_k"] > 6.91 for x in rs)]
    out["task_level"] = {"n_tasks": len(by_task),
                         "ell_hit": len(task_hit), "ell_ci": wilson(len(task_hit), len(by_task)),
                         "ell_k_hit": len(task_hit_k), "ell_k_ci": wilson(len(task_hit_k), len(by_task))}
    rng = random.Random(20261224)
    keys = list(by_task)
    boot = []
    for _ in range(2000):
        sample = [rng.choice(keys) for _ in keys]
        hit = sum(1 for t in sample if any(x["ell"] > 6.91 for x in by_task[t]))
        boot.append(hit / len(sample))
    boot.sort()
    out["task_level"]["ell_bootstrap_ci"] = [boot[50], boot[1949]]
    missing = [t for t, v in summary.items() if v.get("candidates", 0) == 0]
    out["missing_tasks"] = {"n": len(missing), "ids": missing}
    out["greedy"] = {"first_mismatch_zero": sum(r["first_mismatch"] == 0 for r in recs),
                     "first_mismatch_none": sum(r["first_mismatch"] is None for r in recs),
                     "argmax_match_median": st.median([r["argmax_match_rate"] for r in recs
                                                       if r["argmax_match_rate"] is not None]),
                     "prefix_match_median": st.median([r["prefix_match_tokens"] for r in recs
                                                       if r["prefix_match_tokens"] is not None])}
    out["concentration"] = {"worst3_share_median": st.median([r["worst3_share"] for r in recs]),
                            "n_p_lt_01_median": st.median([r["n_p_lt_01"] for r in recs]),
                            "n_p_lt_001_median": st.median([r["n_p_lt_001"] for r in recs])}
    out["min_ell"] = min(r["ell"] for r in recs)
    out["gap_to_emittable"] = {str(x): out["min_ell"] - x for x in (2.56, 5.22, 5.47)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
