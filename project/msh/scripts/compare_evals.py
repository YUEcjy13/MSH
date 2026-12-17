"""Paired A/B comparison of two rollout directories.

  python -m scripts.compare_evals --a runs/g1_eval_4b_clean3_dev30 --b runs/g1_eval_4b_h0rec_dev30
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def load(src: str) -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(f"{src}/*.json")):
        if p.endswith("summary.json"):
            continue
        try:
            d = json.loads(Path(p).read_text())
        except Exception:
            continue
        if "task_id" in d and "success" in d:
            out[d["task_id"]] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    ids = sorted(set(A) & set(B))
    rows = []
    for t in ids:
        sa, sb = bool(A[t].get("success")), bool(B[t].get("success"))
        ca = (A[t].get("meta", {}).get("student_usage") or {}).get("completion_tokens") or 0
        cb = (B[t].get("meta", {}).get("student_usage") or {}).get("completion_tokens") or 0
        rows.append({"task_id": t, "a": sa, "b": sb, "delta_tokens": cb - ca,
                     "steps_a": len(A[t].get("steps", [])), "steps_b": len(B[t].get("steps", []))})
    n = len(rows)
    sa = sum(r["a"] for r in rows)
    sb = sum(r["b"] for r in rows)
    print(f"paired tasks: {n}")
    print(f"A success: {sa}/{n} = {sa/n if n else 0:.3f}; B success: {sb}/{n} = {sb/n if n else 0:.3f}")
    n11 = sum(1 for r in rows if r["a"] and r["b"])
    n10 = sum(1 for r in rows if r["a"] and not r["b"])
    n01 = sum(1 for r in rows if (not r["a"]) and r["b"])
    n00 = sum(1 for r in rows if (not r["a"]) and (not r["b"]))
    print(f"transitions (A->B): n11={n11} n10={n10} n01={n01} n00={n00}")
    print(f"FRR (failure recovery)={n01/(n01+n00) if n01+n00 else 0:.3f}; "
          f"SRR (success retention)={n11/(n11+n10) if n11+n10 else 0:.3f}")
    print("mean completion token delta (B-A):", round(sum(r["delta_tokens"] for r in rows) / n, 1) if n else 0)
    print("| task | A | B | steps A/B | delta tok |")
    print("|---|---|---|---|---|")
    for r in rows:
        if r["a"] != r["b"] or abs(r["delta_tokens"]) > 500:
            print(f"| {r['task_id']} | {r['a']} | {r['b']} | {r['steps_a']}/{r['steps_b']} | {r['delta_tokens']} |")
    if a.out:
        Path(a.out).write_text(json.dumps({"a": a.a, "b": a.b, "n": n, "success_a": sa, "success_b": sb, "rows": rows},
                                          ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
