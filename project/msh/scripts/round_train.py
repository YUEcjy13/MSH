"""One model-update stage of a full MSH round.

Reads the diagnosis repairs/routing, keeps internalize-cluster repairs, builds
weighted SFT data (with same-cluster component text removed), and continues
LoRA training from theta_t.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.backends import SubprocessTrainingBackend
from msh.harness import DeploymentHarness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--repairs", default="")
    ap.add_argument("--routing", default="")
    ap.add_argument("--harness-json", default="")
    ap.add_argument("--warmstart", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--python", default="")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--tw", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--arm", default="msh", help="label written into model_update.json")
    ap.add_argument("--out-root", default="")
    a = ap.parse_args()

    store = ArtifactStore(a.out_root or None)
    rd = store.round_dir(a.run_id, a.round)
    repairs = json.loads(Path(a.repairs).read_text()) if a.repairs else store.read_json(a.run_id, f"round_{a.round:03d}/repairs.json")
    routing = json.loads(Path(a.routing).read_text()) if a.routing else store.read_json(a.run_id, f"round_{a.round:03d}/routing.json")
    harness = DeploymentHarness.load(a.harness_json) if a.harness_json else DeploymentHarness()
    internal = {k for k, v in routing.items() if v == "internalize"}
    catalog = store.read_json(a.run_id, f"round_{a.round:03d}/catalog.json") or {}
    cluster_by_repair = {}
    for cluster in catalog.get("clusters", []):
        cid = str(cluster.get("id"))
        for item in cluster.get("evidence", []):
            cluster_by_repair[(str(item.get("task_id")), str(item.get("category") or "unlocated"))] = cid
    def cid_for(r):
        key = (str(r.get("task_id")), str(r.get("category") or "unlocated"))
        return cluster_by_repair.get(key, key[1])
    reps = [r for r in repairs if routing.get(cid_for(r), "defer") == "internalize"]
    cluster_by_task = {str(r.get("task_id")): cid_for(r) for r in reps}
    tb = SubprocessTrainingBackend(
        python=a.python or __import__("sys").executable,
        warmstart_path=a.warmstart,
        out_root=str(rd / "model"),
        base_model=a.base_model,
        init_adapter=a.init_adapter,
        epochs=a.epochs,
        max_length=a.max_length,
        tw=a.tw,
        repeat=a.repeat,
        harness=harness,
        cluster_by_task=cluster_by_task,
        seed=a.seed,
        lr=a.lr,
        arm=a.arm,
    )
    update = tb(reps, routing, a.init_adapter)
    store.write_round_json(a.run_id, a.round, "model_update.json", asdict(update))
    print(json.dumps({"run_id": a.run_id, "round": a.round, "arm": a.arm, "seed": a.seed,
                      "lr": a.lr, "internal_clusters": sorted(internal),
                      "kept_repairs": len(reps), "accepted": update.accepted,
                      "theta_path": update.theta_path, "reason": update.reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()
