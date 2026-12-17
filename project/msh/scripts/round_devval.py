"""Rebuild the dev_val failure set for the current (theta, H).

The teaching harness is evaluated on failures of the *current* student/harness,
not on a stale set.  Failures are saved as full trajectories; the teaching
stage uses them as S_val.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.backends import RolloutBackend
from msh.config import PROJECT_ROOT
from msh.harness import DeploymentHarness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--harness-json", default="")
    ap.add_argument("--split", default="dev_val")
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out-root", default="")
    a = ap.parse_args()

    store = ArtifactStore(a.out_root or None)
    rd = store.round_dir(a.run_id, a.round)
    manifest = json.loads((PROJECT_ROOT / "manifests" / "splits_manifest.json").read_text())
    ids = [x for x in a.task_ids.split(",") if x] or list(manifest[a.split])
    harness = DeploymentHarness.load(a.harness_json) if a.harness_json else DeploymentHarness()
    rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed, model_name=a.alias)
    trajs = rb.rollout(ids, harness)
    out_dir = rd / "devval_rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for t in trajs:
        t.save(out_dir / f"{t.task_id}.json")
        if not t.success:
            failures.append(t.task_id)
    from scripts.evaluate import _metrics
    metrics = _metrics({t.task_id: t.to_json() for t in trajs}, ids)
    payload = {"run_id": a.run_id, "round": a.round, "split": a.split,
               "n_tasks": len(ids), "n_loaded": len(trajs), "n_failures": len(failures),
               "failures": failures, "metrics": metrics, "dir": str(out_dir)}
    (rd / "devval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in payload.items() if k != "metrics"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
