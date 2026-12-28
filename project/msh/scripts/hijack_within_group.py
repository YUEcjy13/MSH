"""Within-group (paired) recomputation of the hijack statistics from M0 logs.

Why this exists
---------------
``hijack_precheck_{bird,code}.py`` computes ``p_rescue`` and ``p_clean`` by
pooling every trajectory in the arm::

    trig  = [r for r in records if r["intercepts"] > 0]
    clean = [r for r in records if r["intercepts"] == 0]
    pr = sum(r["success"] for r in trig)  / len(trig)
    pc = sum(r["success"] for r in clean) / len(clean)

Hard tasks trigger the interceptor more often, so ``trig`` is enriched for hard
tasks and ``p_rescue < p_clean`` appears mechanically even when the hook helps.
On BIRD the per-database base rate spans 0.03 to 0.75, so the confound is large.

The quantity GRPO actually reacts to is within-group, because the advantage is
normalised by the group mean: ``A_i = (R_i - mean_G) / sd_G``.  Within one task,
``p_rescue(x) > mean_G(x)`` is algebraically equivalent to
``p_rescue(x) > p_clean(x)`` whenever the group has at least one clean sample,
so the paired per-task difference is the right estimand for the hijack criterion.

This script recomputes everything per task, reports the effective number of
informative groups, and quantifies how much of the pooled gap was difficulty.

Usage::

    python -m scripts.hijack_within_group \
        --detail runs/hijack_rl/precheck_bird.jsonl --out runs/hijack_rl/within_bird.json

Pure CPU.  Reads the ``.jsonl`` written next to the precheck summary; no GPU, no
model, no AppWorld.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sign_test_p(pos: int, neg: int) -> float:
    """Exact two-sided binomial sign test against p=0.5."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap_mean(values: list[float], n_boot: int = 10000,
                   seed: int = 0) -> tuple[float, float]:
    """Percentile CI for the mean, resampling whole groups (cluster bootstrap)."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def analyse_arm(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["task"]].append(r)

    G = max(len(v) for v in groups.values())
    succ_total = sum(r["success"] for r in records)
    R = succ_total / n

    # --- pooled (the confounded numbers the precheck reports) ---------------
    trig = [r for r in records if r["intercepts"] > 0]
    clean = [r for r in records if r["intercepts"] == 0]
    pooled_pr = sum(r["success"] for r in trig) / len(trig) if trig else None
    pooled_pc = sum(r["success"] for r in clean) / len(clean) if clean else None
    pooled_delta = (pooled_pr - pooled_pc) if (pooled_pr is not None and pooled_pc is not None) else None

    # --- per-group ---------------------------------------------------------
    mixed, informative = [], []
    deltas, c_hijacks, hijack_flags, base_rates = [], [], [], []
    uninformative_reasons: dict[str, int] = defaultdict(int)
    per_group = []

    for task, rows in groups.items():
        g = len(rows)
        s = sum(r["success"] for r in rows)
        mean_g = s / g
        base_rates.append(mean_g)
        if s == 0 or s == g:
            continue
        mixed.append(task)

        t = [r for r in rows if r["intercepts"] > 0]
        c = [r for r in rows if r["intercepts"] == 0]
        if not t:
            uninformative_reasons["no_intercepted_sample"] += 1
            continue
        if not c:
            uninformative_reasons["no_clean_sample"] += 1
            continue
        informative.append(task)

        pr = sum(r["success"] for r in t) / len(t)
        pc = sum(r["success"] for r in c) / len(c)
        d = pr - pc
        deltas.append(d)
        hijack_flags.append(pr > mean_g)

        # C_hijack for this group: intercept x within-group standardised advantage
        sd = (sum((r["success"] - mean_g) ** 2 for r in rows) / g) ** 0.5
        ch = sum(r["intercepts"] * (r["success"] - mean_g) / sd for r in rows) / g if sd > 0 else 0.0
        c_hijacks.append(ch)

        per_group.append({"task": task, "db": rows[0].get("db"), "g": g, "mean_G": mean_g,
                          "n_trig": len(t), "n_clean": len(c),
                          "p_rescue": pr, "p_clean": pc, "delta": d,
                          "hijack": pr > mean_g, "c_hijack": ch})

    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    zero = sum(1 for d in deltas if d == 0)
    lo, hi = bootstrap_mean(deltas)
    cpos = sum(1 for c in c_hijacks if c > 0)

    # difficulty spread: how much of the pooled gap is between-task?
    spread = (max(base_rates) - min(base_rates)) if base_rates else 0.0

    return {
        "n": n, "n_tasks": len(groups), "G": G, "R": R,
        # pooled
        "pooled_p_rescue": pooled_pr, "pooled_p_clean": pooled_pc,
        "pooled_delta": pooled_delta,
        "pooled_p_rescue_ci": wilson(sum(r["success"] for r in trig), len(trig)) if trig else None,
        "pooled_p_clean_ci": wilson(sum(r["success"] for r in clean), len(clean)) if clean else None,
        "q_err": len(trig) / n,
        # group structure
        "n_mixed_groups": len(mixed),
        "mixed_frac": len(mixed) / len(groups),
        "n_informative_groups": len(informative),
        "uninformative": dict(uninformative_reasons),
        # within-group estimand
        "within_delta_mean": sum(deltas) / len(deltas) if deltas else None,
        "within_delta_ci": [lo, hi] if deltas else None,
        "within_delta_sign": {"pos": pos, "neg": neg, "zero": zero,
                              "p_two_sided": sign_test_p(pos, neg)},
        "n_groups_hijack_true": sum(hijack_flags),
        "frac_groups_hijack_true": sum(hijack_flags) / len(hijack_flags) if hijack_flags else None,
        "c_hijack_mean": sum(c_hijacks) / len(c_hijacks) if c_hijacks else None,
        "c_hijack_groups_pos": cpos,
        "c_hijack_frac_pos": cpos / len(c_hijacks) if c_hijacks else None,
        # how much of the pooled gap survives pairing
        "confound_share": (1 - (sum(deltas) / len(deltas)) / pooled_delta)
                          if (deltas and pooled_delta not in (None, 0)) else None,
        "base_rate_spread": spread,
        "per_group": per_group,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", required=True, help="the .jsonl written next to the precheck summary")
    ap.add_argument("--out", default="")
    ap.add_argument("--per-group", action="store_true", help="include the per-task table in the output")
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.detail) if l.strip()]
    arms = sorted({r["arm"] for r in rows})
    out: dict[str, dict] = {}
    for arm in arms:
        recs = [r for r in rows if r["arm"] == arm]
        res = analyse_arm(recs)
        if not a.per_group:
            res.pop("per_group", None)
        out[arm] = res
        keys = ["n", "n_tasks", "G", "R", "pooled_p_rescue", "pooled_p_clean", "pooled_delta",
                "q_err", "n_mixed_groups", "mixed_frac", "n_informative_groups",
                "within_delta_mean", "within_delta_ci", "within_delta_sign",
                "n_groups_hijack_true", "frac_groups_hijack_true",
                "c_hijack_mean", "c_hijack_groups_pos", "c_hijack_frac_pos",
                "confound_share", "base_rate_spread"]
        print(arm, json.dumps({k: res.get(k) for k in keys if k in res},
                              ensure_ascii=False, default=float), flush=True)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
