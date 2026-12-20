"""Trigger specificity: does a component's pattern fire only where it should?

``cluster.infer_trigger_patterns`` picks tokens that appear in a majority of a
cluster's *failure* observations.  Nothing checks the other side, so a generic
token (``Output``, ``error``, ``Traceback``, a common API name) qualifies and the
component ends up firing on every task -- including the ones the student already
solves.  E17 measured exactly that: the accepted ``wrong_endpoint_or_param``
component fired 21-33 times per 32-task seed and cost 5.5pp on the panel, with
the loss concentrated on the tasks theta0 could already do.

The audit is pure CPU and runs *before* any acceptance rollout, so an
over-broad trigger is rejected without spending GPU time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def observation_texts(traj: dict) -> list[str]:
    """Environment outputs of one trajectory json (what a RecoveryHook sees)."""
    out = []
    for s in traj.get("steps", []) or []:
        o = s.get("output")
        if o:
            out.append(str(o))
    return out


def fire_rate(pattern: str, texts: list[str]) -> float:
    """Share of observations in which ``pattern`` matches."""
    if not pattern or not texts:
        return 0.0
    rx = re.compile(pattern, flags=re.IGNORECASE)
    return sum(1 for t in texts if rx.search(t)) / len(texts)


def trigger_specificity(pattern: str, fail_texts: list[str], success_texts: list[str],
                        max_success_rate: float = 0.10, min_lift: float = 2.0) -> dict:
    """Compare the pattern's fire rate on failures against successful trajectories.

    ``ok`` requires both that the pattern is not a near-constant (it must fire on
    the failure observations) and that it stays rare on observations of
    trajectories the student already solves.  ``lift`` is the ratio of the two
    rates; a pattern that fires 60% of the time on failures and 55% of the time
    on successes is global, whatever its text says.
    """
    fr_fail = fire_rate(pattern, fail_texts)
    fr_succ = fire_rate(pattern, success_texts)
    lift = (fr_fail / fr_succ) if fr_succ > 0 else (float("inf") if fr_fail > 0 else 0.0)
    reasons = []
    if not pattern:
        reasons.append("no_pattern")
    if fr_fail <= 0.0:
        reasons.append("never_fires_on_failures")
    if fr_succ > max_success_rate:
        reasons.append(f"fires_on_successes={fr_succ:.3f}>{max_success_rate}")
    if lift < min_lift:
        reasons.append(f"lift={lift:.2f}<{min_lift}")
    return {"pattern": pattern, "fire_rate_fail": fr_fail, "fire_rate_success": fr_succ,
            "lift": lift, "ok": not reasons, "reasons": reasons,
            "n_fail_obs": len(fail_texts), "n_success_obs": len(success_texts)}


def load_observations(paths: list[str | Path], only_success: bool | None = None) -> list[str]:
    """Collect observation texts from trajectory json files or directories."""
    texts: list[str] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.json")) if p.is_dir() else [p]
        for f in files:
            try:
                traj = json.loads(f.read_text())
            except Exception:
                continue
            if only_success is not None and bool(traj.get("success")) is not only_success:
                continue
            texts.extend(observation_texts(traj))
    return texts


def audit_candidates(candidates: list[dict], fail_texts: list[str], success_texts: list[str],
                     max_success_rate: float = 0.10, min_lift: float = 2.0) -> list[dict]:
    """Per-candidate trigger audit; ``ok=False`` should block the acceptance run."""
    out = []
    for c in candidates:
        trig = c.get("trigger") or {}
        pattern = str(trig.get("error_pattern") or (c.get("meta") or {}).get("pattern") or "")
        res = trigger_specificity(pattern, fail_texts, success_texts,
                                  max_success_rate=max_success_rate, min_lift=min_lift)
        res.update({"candidate": c.get("id"), "kind": c.get("kind"), "cluster": c.get("cluster")})
        out.append(res)
    return out
