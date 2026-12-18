"""Multiple-comparison correction for the MSH arm family.

The protocol pre-registers one primary comparison (MSH vs warm-only) and treats
every other arm as secondary.  Secondary p-values are corrected with
Holm-Bonferroni, which controls the family-wise error rate without assuming
independence and is uniformly more powerful than plain Bonferroni.

Only Multi-Harness RL among the works we surveyed corrects for multiplicity
(99% Bonferroni CI), and its conclusion was precisely that every RL arm's gain
fell below the detection threshold - which is the point of correcting.
"""

from __future__ import annotations


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down correction.

    Returns ``{key: {"p": p, "p_adjusted": p_adj, "reject": bool}}`` with the
    adjusted p-values monotone in the original order.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    running = 0.0
    rejected_so_far = True
    for i, (key, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        reject = rejected_so_far and adj <= alpha
        if not reject:
            rejected_so_far = False
        out[key] = {"p": p, "p_adjusted": adj, "reject": reject, "rank": i + 1}
    return out


def adjust_comparisons(comparisons: dict[str, dict], alpha: float = 0.05,
                       primary: str | None = None) -> dict[str, dict]:
    """Attach Holm-adjusted p-values to an eval_matrix ``comparisons`` mapping.

    ``primary`` (a comparison key) is excluded from the family: it is the
    pre-registered primary test and is reported unadjusted.
    """
    family = {k: float(v.get("p_one_sided", 1.0)) for k, v in comparisons.items()
              if k != primary}
    adjusted = holm_bonferroni(family, alpha=alpha) if family else {}
    out = {}
    for k, v in comparisons.items():
        entry = dict(v)
        if k == primary:
            entry["family"] = "primary"
            entry["p_adjusted"] = entry.get("p_one_sided")
            entry["reject"] = entry.get("p_one_sided", 1.0) <= alpha
        elif k in adjusted:
            entry["family"] = "secondary"
            entry.update({kk: vv for kk, vv in adjusted[k].items() if kk != "p"})
        out[k] = entry
    return out
