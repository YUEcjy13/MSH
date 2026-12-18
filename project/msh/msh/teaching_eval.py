"""Compute teaching-harness objectives from repair records.

Used by the GEPA-style teaching evolution: the same dev_val failure set is
repaired under two template versions, then compared by paired bootstrap on
``Cov - lambda * kappa_bar``.
"""

from __future__ import annotations

from statistics import mean

from msh.teaching_evolution import TeachingEval


def _kappa_of(r: dict) -> float | None:
    level = r.get("chosen_level")
    lr = next((x for x in r.get("levels", []) if x.get("level") == level), None)
    if not lr or not lr.get("kappa"):
        return None
    k = lr["kappa"]
    v = k.get("kappa_per_token")
    if v is None:
        v = float(k.get("kappa", 0.0)) / max(float(k.get("mean_tokens", 1.0)), 1.0)
    return float(v)


def evaluate_repairs(repairs: list[dict], kappa_max: float | None = None,
                     lam: float = 0.5) -> TeachingEval:
    n = len(repairs)
    kappas: list[float] = []
    scores: list[float] = []
    covered: list[int] = []
    per_state_kappa: list[float | None] = []
    state_ids: list[str] = []
    leak = 0
    for r in repairs:
        k = _kappa_of(r) if r.get("status") == "repaired" else None
        ok = k is not None and (kappa_max is None or k <= kappa_max)
        covered.append(1 if ok else 0)
        per_state_kappa.append(k if ok else None)
        state_ids.append(str(r.get("task_id", "")))
        if ok:
            kappas.append(k)
            scores.append(1.0 - lam * k)
        else:
            scores.append(0.0)
        leak += sum(1 for x in r.get("levels", []) if x.get("audit_ok") is False)
    cov = sum(covered) / n if n else 0.0
    kb = mean(kappas) if kappas else None
    return TeachingEval(n_states=n, coverage=cov, kappa_bar=kb, leak=leak,
                        per_state_scores=scores, per_state_covered=covered,
                        state_ids=state_ids, per_state_kappa=per_state_kappa)
