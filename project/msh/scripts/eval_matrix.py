"""Evaluate a matrix of (student LoRA alias × deployment harness).

Used for the 2×2 cells J(theta_t/H_t), J(theta_t/H0), J(theta_0/H_t),
J(theta_0/H0), and for component acceptance.  It assumes one vLLM server is
already serving all aliases (see scripts/eval_matrix.slurm).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.backends import RolloutBackend
from msh.harness import DeploymentHarness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_sel")
    ap.add_argument("--aliases", required=True, help="comma-separated vLLM model aliases")
    ap.add_argument("--harnesses", required=True, help="comma-separated harness JSON paths, or 'H0'")
    ap.add_argument("--task-ids", default="", help="comma-separated; default full split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()

    from msh.config import PROJECT_ROOT
    from scripts.evaluate import _metrics

    if a.task_ids:
        ids = [x for x in a.task_ids.split(",") if x]
    else:
        ids = list(json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())[a.split])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    matrix = {}
    for alias in [x.strip() for x in a.aliases.split(",") if x.strip()]:
        for hspec in [x.strip() for x in a.harnesses.split(",") if x.strip()]:
            h = DeploymentHarness(harness_id="H0") if hspec == "H0" else DeploymentHarness.load(hspec)
            hname = hspec if hspec == "H0" else Path(hspec).stem
            rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed, model_name=alias)
            trajs = rb.rollout(ids, h)
            records = {t.task_id: t.to_json() for t in trajs}
            metrics = _metrics(records, ids)
            cell = {"alias": alias, "harness": hname, "metrics": metrics}
            matrix[f"{alias}|{hname}"] = cell
            (out / f"{alias}__{hname}.json").write_text(json.dumps(cell, ensure_ascii=False, indent=1))
            print(json.dumps({k: v for k, v in cell.items() if k != "metrics"}, ensure_ascii=False))
    (out / "matrix.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
