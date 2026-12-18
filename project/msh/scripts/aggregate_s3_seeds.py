"""Aggregate per-seed S3 pair evaluations (MSH vs warm-only).

Each seed is evaluated by ``scripts/eval_matrix`` in its own directory.  This
script averages per-task success over training seeds, then runs the same
scenario/family cluster bootstrap used by the protocol.  It also reports each
seed's paired delta so training-seed variance is visible.

  python -m scripts.aggregate_s3_seeds --matrix runs/b2/s3/s100/matrix.json \
      --matrix runs/b2/s3/s101/matrix.json --matrix runs/b2/s3/s102/matrix.json \
      --alias-a-prefix msh --alias-b-prefix warm --out runs/b2/s3/aggregate.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cell(cells: dict, prefix: str) -> dict:
    hits = [v for k, v in cells.items() if k.startswith(prefix) and k.endswith("|H0")]
    if len(hits) != 1:
        raise SystemExit(f"expected one {prefix}*|H0 cell, got {[k for k in cells if k.startswith(prefix)]}")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", action="append", required=True)
    ap.add_argument("--alias-a-prefix", default="msh")
    ap.add_argument("--alias-b-prefix", default="warm")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from msh.evaluation import task_groups
    from msh.search import bootstrap_report

    per_seed: list[dict] = []
    seed_a: list[dict[str, float]] = []
    seed_b: list[dict[str, float]] = []
    tasks: list[str] | None = None
    for path in a.matrix:
        data = json.loads(Path(path).read_text())
        ca = _cell(data["cells"], a.alias_a_prefix)
        cb = _cell(data["cells"], a.alias_b_prefix)
        pa, pb = ca["per_task_success"], cb["per_task_success"]
        common = sorted(set(pa) & set(pb))
        if tasks is None:
            tasks = common
        elif tasks != common:
            raise SystemExit(f"{path}: task set differs from previous matrices")
        groups = task_groups(common, {t: t.rsplit("_", 1)[0] for t in common})
        rep = bootstrap_report([pa[t] for t in common], [pb[t] for t in common],
                               groups=groups, n_boot=2000, seed=20261214)
        seed_a.append(pa); seed_b.append(pb)
        per_seed.append({"matrix": path, "n_tasks": len(common),
                         "a_tgc": sum(pa[t] for t in common) / len(common),
                         "b_tgc": sum(pb[t] for t in common) / len(common),
                         **rep})

    assert tasks is not None
    avg_a = {t: sum(p[t] for p in seed_a) / len(seed_a) for t in tasks}
    avg_b = {t: sum(p[t] for p in seed_b) / len(seed_b) for t in tasks}
    groups = task_groups(tasks, {t: t.rsplit("_", 1)[0] for t in tasks})
    pooled = bootstrap_report([avg_a[t] for t in tasks], [avg_b[t] for t in tasks],
                              groups=groups, n_boot=2000, seed=20261214)
    result = {
        "n_seeds": len(a.matrix), "n_tasks": len(tasks),
        "alias_a_prefix": a.alias_a_prefix, "alias_b_prefix": a.alias_b_prefix,
        "a_tgc": sum(avg_a.values()) / len(tasks),
        "b_tgc": sum(avg_b.values()) / len(tasks),
        "pooled": pooled, "per_seed": per_seed,
        "per_task_a": avg_a, "per_task_b": avg_b,
    }
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("per_task")},
                     ensure_ascii=False, indent=1))
    if a.out:
        p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
