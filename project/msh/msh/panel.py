"""Deterministic, stratified selection of the failure panel.

The panel is the set of failed states that the teaching harness is allowed to
repair in a round.  Two properties matter:

* **Reproducibility.**  "The first N failures" is not a panel: rollout order
  depends on worker scheduling, so the same run would select different states.
  Selection here is a pure function of (failure ids, metadata, cap, seed).
* **Coverage.**  A panel drawn from the head of a list over-represents whatever
  scenarios happen to sort first.  States are grouped by
  ``app x difficulty x capability`` and drawn round-robin, so every stratum
  present in the failure set is represented before any stratum is repeated.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def load_family_metadata(path: str | Path) -> dict[str, dict]:
    """``{family_id: {...}}`` from ``extension/appworld-dev/manifests/family_metadata.json``."""
    data = json.loads(Path(path).read_text())
    return data.get("families", data)


def task_meta(task_id: str, families: dict[str, dict],
              apps: dict[str, str] | None = None) -> dict:
    """Stratum metadata for one task id (extension family or official scenario)."""
    family = task_id.rsplit("_", 1)[0]
    fam = families.get(family)
    if fam:
        return {
            "family": family,
            "difficulty": fam.get("difficulty_label", "unknown"),
            "capability": fam.get("capability_primary", "unknown"),
            "app": (apps or {}).get(family, "unknown"),
            "source": "extension",
        }
    return {"family": family, "difficulty": "official", "capability": "official",
            "app": (apps or {}).get(family, "official"), "source": "official"}


def stratum_key(meta: dict) -> str:
    return f"{meta['app']}|{meta['difficulty']}|{meta['capability']}"


def stratified_panel(failures: list[str], families: dict[str, dict],
                     max_n: int, per_stratum: int = 0, seed: int = 20261218,
                     apps: dict[str, str] | None = None,
                     exclude: set[str] | None = None) -> dict:
    """Pick at most ``max_n`` failure ids, round-robin over strata.

    ``per_stratum`` > 0 caps how many states one stratum may contribute in a
    single pass (0 = no cap beyond the round-robin order).  ``exclude`` removes
    ids that must not be re-selected (for example states already repaired in an
    earlier round when the protocol forbids repeats).
    """
    ids = [t for t in sorted(set(failures)) if not (exclude and t in exclude)]
    if not ids:
        return {"task_ids": [], "strata": {}, "n_failures_total": 0, "seed": seed}
    buckets: dict[str, list[str]] = {}
    meta_by_id: dict[str, dict] = {}
    for t in ids:
        m = task_meta(t, families, apps)
        meta_by_id[t] = m
        buckets.setdefault(stratum_key(m), []).append(t)
    rng = random.Random(seed)
    for key in buckets:
        rng.shuffle(buckets[key])
    order = sorted(buckets)
    picked: list[str] = []
    counts = {k: 0 for k in order}
    cursor = {k: 0 for k in order}
    while len(picked) < max_n:
        progressed = False
        for key in order:
            if len(picked) >= max_n:
                break
            if per_stratum and counts[key] >= per_stratum:
                continue
            while cursor[key] < len(buckets[key]) and buckets[key][cursor[key]] in picked:
                cursor[key] += 1
            if cursor[key] >= len(buckets[key]):
                continue
            picked.append(buckets[key][cursor[key]])
            cursor[key] += 1
            counts[key] += 1
            progressed = True
        if not progressed:
            break
    return {
        "task_ids": picked,
        "strata": {k: counts[k] for k in order},
        "strata_available": {k: len(v) for k, v in buckets.items()},
        "n_failures_total": len(ids),
        "n_selected": len(picked),
        "per_stratum": per_stratum,
        "seed": seed,
        "meta": {t: meta_by_id[t] for t in picked},
    }
