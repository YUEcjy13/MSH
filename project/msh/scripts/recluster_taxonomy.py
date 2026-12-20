"""Re-cluster an existing repair run by the coarse failure taxonomy.

The locator's free-form categories produced 19 labels for 22 states, so no
cluster reached Externalizer(n_min=3).  This reads ``repairs.json`` and writes a
new ``catalog.json`` grouped by ``msh.taxonomy.coarse_category``; it does not
re-run the ladder.  ``--externalize`` lists the coarse classes to route to the
harness (the rest are deferred).

  python -m scripts.recluster_taxonomy --repairs runs/.../repairs.json \
      --out-root runs/full --run-id b2_ext --externalize premature_completion,wrong_endpoint_or_param
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.cluster import ClusterCatalog, ClusterRecord, RepairEvidence
from msh.taxonomy import coarse_category


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--externalize", default="premature_completion,wrong_endpoint_or_param")
    a = ap.parse_args()

    repairs = json.loads(Path(a.repairs).read_text())
    for d in repairs:
        d["category"] = coarse_category(d.get("category"))
    by: dict[str, list[RepairEvidence]] = {}
    for d in repairs:
        ev = RepairEvidence.from_repair_json(d)
        by.setdefault(ev.category, []).append(ev)
    cat = ClusterCatalog(n_min=a.n_min)
    for cid in sorted(by):
        cat.add(ClusterRecord(id=cid, category=cid, evidence=by[cid]))
    wanted = {x.strip() for x in a.externalize.split(",") if x.strip()}
    routing = {cid: ("externalize" if cid in wanted and rec.n_states >= a.n_min else "defer")
               for cid, rec in cat.clusters.items()}
    rd = Path(a.out_root) / a.run_id / f"round_{a.round:03d}"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "repairs.json").write_text(json.dumps(repairs, ensure_ascii=False, indent=1))
    (rd / "catalog.json").write_text(json.dumps(cat.to_dict(), ensure_ascii=False, indent=1))
    (rd / "routing.json").write_text(json.dumps(routing, ensure_ascii=False, indent=1))
    print(json.dumps({"clusters": {k: v.n_states for k, v in cat.clusters.items()},
                      "routing": routing}, ensure_ascii=False))


if __name__ == "__main__":
    main()
