"""Merge the shards of one full-ladder repair run.

The S2 panel is run as independent Slurm shards on the teacher-capable GPUs.
Every shard writes its own ``repairs.json``; the arm builder needs one combined
record set so all arms are paired over the same states.

  python -m scripts.merge_ladder --out-root runs/full \
      --run-id b2_ladder32_a_1985276 --run-id b2_ladder32_b_1985277 \
      --merged-id b2_ladder32_merged

The merged run keeps the same ``round_000`` layout, so
``scripts/build_arms --repairs <merged>/round_000/repairs.json`` works unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_shard(out_root: Path, run_id: str, round_index: int) -> tuple[list[dict], dict]:
    rd = out_root / run_id / f"round_{round_index:03d}"
    repairs_path = rd / "repairs.json"
    if not repairs_path.exists():
        partial = rd / "repairs.partial.json"
        if partial.exists():
            raise SystemExit(
                f"{run_id}: final repairs.json missing, only {partial.name}; "
                "the shard probably timed out. Resume it before merging."
            )
        raise SystemExit(f"{run_id}: missing {repairs_path}")
    repairs = json.loads(repairs_path.read_text())
    diag_path = rd / "diagnosis.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    return repairs, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--run-id", action="append", required=True,
                    help="shard run id; repeat for each shard")
    ap.add_argument("--merged-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--kappa-max", type=float, default=0.5)
    a = ap.parse_args()

    from msh.cluster import RepairEvidence, build_catalog

    out_root = Path(a.out_root)
    by_task: dict[str, dict] = {}
    costs: list[dict] = []
    shards: dict[str, int] = {}
    for rid in a.run_id:
        repairs, diag = _load_shard(out_root, rid, a.round)
        shards[rid] = len(repairs)
        if diag.get("cost"):
            costs.append(diag["cost"])
        for rep in repairs:
            tid = str(rep.get("task_id"))
            if not tid or tid == "None":
                raise SystemExit(f"{rid}: repair without task_id")
            if tid in by_task and by_task[tid] != rep:
                raise SystemExit(f"duplicate task {tid} with different records across shards")
            by_task[tid] = rep

    merged = [by_task[t] for t in sorted(by_task)]
    status: dict[str, int] = {}
    levels: dict[str, int] = {}
    for rep in merged:
        status[rep.get("status", "?")] = status.get(rep.get("status", "?"), 0) + 1
        lv = str(rep.get("chosen_level")) if rep.get("chosen_level") is not None else "none"
        levels[lv] = levels.get(lv, 0) + 1

    # Aggregate the four cost axes across shards (teacher meter is additive).
    total_cost: dict = {}
    for cost in costs:
        for key, val in cost.items():
            if key == "teacher":
                teacher = total_cost.setdefault("teacher", {})
                for tk, tv in (val or {}).items():
                    if isinstance(tv, dict):
                        dst = teacher.setdefault(tk, {})
                        for kk, vv in tv.items():
                            if isinstance(vv, (int, float)):
                                dst[kk] = dst.get(kk, 0) + vv
                    elif isinstance(tv, (int, float)):
                        teacher[tk] = teacher.get(tk, 0) + tv
            elif isinstance(val, (int, float)):
                total_cost[key] = total_cost.get(key, 0) + val

    catalog = build_catalog(
        [RepairEvidence.from_repair_json(r) for r in merged],
        n_min=a.n_min,
    )
    profile = catalog.to_profile(a.kappa_max)
    tasks = [str(r["task_id"]) for r in merged]

    rd = out_root / a.merged_id / f"round_{a.round:03d}"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "repairs.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1))
    (rd / "catalog.json").write_text(json.dumps(catalog.to_dict(), ensure_ascii=False, indent=1))
    (rd / "profile.json").write_text(json.dumps(profile.table(a.kappa_max), ensure_ascii=False, indent=1))
    (rd / "diagnosis.json").write_text(json.dumps({
        "run_id": a.merged_id, "round": a.round, "split": "train",
        "tasks": tasks, "n_failures": len(merged),
        "shards": shards, "status": status, "chosen_levels": levels,
        "cost": total_cost,
    }, ensure_ascii=False, indent=1))
    (rd / "merge_manifest.json").write_text(json.dumps({
        "shards": a.run_id, "n_merged": len(merged), "tasks": tasks,
        "status": status, "chosen_levels": levels,
    }, ensure_ascii=False, indent=1))
    print(json.dumps({"merged_id": a.merged_id, "n": len(merged), "shards": shards,
                      "status": status, "levels": levels}, ensure_ascii=False))


if __name__ == "__main__":
    main()
