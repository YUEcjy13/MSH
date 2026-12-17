"""Aggregate AppWorld trajectories into TGC / SGC with scenario bootstrap.

TGC = task goal completion (fraction of tasks succeeded).
SGC = scenario goal completion (fraction of scenarios where all tasks succeed).
AppWorld task ids are ``<scenario>_<task>``; the scenario is the prefix.

Examples:
  python -m scripts.evaluate --src runs/rollout_train_r0 --split train
  python -m scripts.evaluate --src A --compare B --split dev_sel
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path


def _load(src: str) -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(f"{src}/*.json")):
        if p.endswith("summary.json"):
            continue
        try:
            d = json.loads(Path(p).read_text())
        except Exception:
            continue
        if "task_id" not in d:
            continue
        out[d["task_id"]] = d
    return out


def _scenario(task_id: str) -> str:
    return task_id.rsplit("_", 1)[0]


def _metrics(records: dict[str, dict], split_ids: list[str]) -> dict:
    task_ok = {t: bool(records.get(t, {}).get("success")) for t in split_ids}
    loaded = sum(1 for t in split_ids if t in records)
    tgc = sum(task_ok.values()) / len(split_ids) if split_ids else 0.0
    tgc_loaded = (sum(task_ok.values()) / loaded) if loaded else 0.0

    scenarios: dict[str, list[str]] = {}
    for t in split_ids:
        scenarios.setdefault(_scenario(t), []).append(t)
    scen_ok = {s: all(task_ok[t] for t in ts) for s, ts in scenarios.items()}
    sgc = sum(scen_ok.values()) / len(scenarios) if scenarios else 0.0
    # Subset evaluations (e.g. 1 task per scenario) leave most tasks unrun;
    # treating them as failures makes the full-split SGC identically zero.
    # ``sgc_evaluated`` only looks at scenarios that have at least one record.
    eval_scen = {s: [t for t in ts if t in records] for s, ts in scenarios.items() if any(t in records for t in ts)}
    sgc_evaluated = (sum(all(task_ok[t] for t in ts) for ts in eval_scen.values()) / len(eval_scen)
                     if eval_scen else 0.0)

    steps = [len(records[t].get("steps", [])) for t in split_ids if t in records]
    stop = {}
    for t in split_ids:
        if t in records:
            r = records[t].get("stop_reason", "")
            stop[r] = stop.get(r, 0) + 1
    return {
        "n_tasks": len(split_ids),
        "n_loaded": loaded,
        "loaded_task_ids": [t for t in split_ids if t in records],
        "n_scenarios": len(scenarios),
        "n_scenarios_evaluated": len(eval_scen),
        "tgc": tgc,
        "tgc_loaded": tgc_loaded,
        "sgc": sgc,
        "sgc_evaluated": sgc_evaluated,
        "task_success": task_ok,
        "scenario_success": scen_ok,
        "scenario_tasks": scenarios,
        "steps_mean": (sum(steps) / len(steps)) if steps else 0.0,
        "steps_median": (sorted(steps)[len(steps) // 2] if steps else 0),
        "stop_reason": stop,
    }


def _bootstrap(metrics: dict, n: int = 2000, seed: int = 20261214) -> dict:
    rng = random.Random(seed)
    # Bootstrap only over tasks that were actually run; otherwise a subset
    # evaluation inherits a spurious cluster of "unrun = failure" tasks.
    loaded = set(metrics.get("loaded_task_ids") or [])
    scen = [(s, [t for t in ts if not loaded or t in loaded])
            for s, ts in metrics["scenario_tasks"].items()]
    scen = [(s, ts) for s, ts in scen if ts]
    if not scen:
        return {}
    tgc_vals, sgc_vals = [], []
    for _ in range(n):
        sample = [scen[rng.randrange(len(scen))] for _ in range(len(scen))]
        tasks = [t for _, ts in sample for t in ts]
        tgc_vals.append(sum(metrics["task_success"][t] for t in tasks) / len(tasks))
        sgc_vals.append(sum(all(metrics["task_success"][t] for t in ts) for _, ts in sample) / len(sample))
    tgc_vals.sort(); sgc_vals.sort()
    lo, hi = int(0.025 * n), int(0.975 * n)

    def ci(v):
        return [v[lo], v[hi - 1]]

    return {"tgc_ci95": ci(tgc_vals), "sgc_ci95": ci(sgc_vals), "n_boot": n, "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--compare", default="", help="optional second trajectory directory")
    ap.add_argument("--out", default="", help="optional JSON output path")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    from msh.config import PROJECT_ROOT

    split_ids = json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())[a.split]
    rec_a = _load(a.src)
    m_a = _metrics(rec_a, split_ids)
    result = {"split": a.split, "src": a.src,
              "metrics": {k: v for k, v in m_a.items()
                           if k not in ("task_success", "scenario_success", "scenario_tasks", "loaded_task_ids")}}
    result["metrics"].update(_bootstrap(m_a, a.boot))

    if a.compare:
        rec_b = _load(a.compare)
        m_b = _metrics(rec_b, split_ids)
        # Paired scenario bootstrap for TGC(A)-TGC(B).
        rng = random.Random(20261214)
        scen = list(m_a["scenario_tasks"].items())
        diffs = []
        for _ in range(a.boot):
            sample = [scen[rng.randrange(len(scen))] for _ in range(len(scen))]
            tasks_a = [t for _, ts in sample for t in ts]
            d = sum(m_a["task_success"][t] - m_b["task_success"][t] for t in tasks_a) / len(tasks_a)
            diffs.append(d)
        diffs.sort()
        lo, hi = int(0.025 * a.boot), int(0.975 * a.boot)
        result["compare"] = a.compare
        result["metrics_b"] = {k: v for k, v in m_b.items()
                               if k not in ("task_success", "scenario_success", "scenario_tasks", "loaded_task_ids")}
        result["delta_tgc"] = m_a["tgc"] - m_b["tgc"]
        result["delta_tgc_ci95"] = [diffs[lo], diffs[hi - 1]]

    print(json.dumps(result, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
