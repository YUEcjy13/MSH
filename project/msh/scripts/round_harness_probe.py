"""Attempt deployment-harness externalization for one diagnosed round.

This is the CPU-side proposal/audit stage of the full round.  It reads the
cluster catalog and routing produced by ``round_diagnose``.  A candidate is
only proposed from clusters routed to externalization and supported by at
least ``n_min`` states; this pilot deliberately keeps the method's n_min=3 so
that a single-state cluster cannot become a global rule.

The heavier paired dev_sel acceptance test is not run here when there are no
candidates.  If candidates exist, they are written for ``component_accept.py``
and remain inactive until accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.cluster import ClusterCatalog
from msh.externalize import Externalizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--trigger-after", type=int, default=1,
                    help="recurrence trigger: inject the note from the n-th occurrence of "
                         "the signature inside one trajectory.  Pick n from "
                         "scripts/audit_trigger (best_after); 1 = fire on every match.")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--use-synthesizer", action="store_true",
                    help="let the teacher generalise the cluster help into a component "
                         "instead of reusing one representative help text")
    a = ap.parse_args()

    store = ArtifactStore(a.out_root or None)
    rd = store.round_dir(a.run_id, a.round)
    catalog_data = store.read_json(a.run_id, f"round_{a.round:03d}/catalog.json")
    routing = store.read_json(a.run_id, f"round_{a.round:03d}/routing.json", {}) or {}
    if not catalog_data:
        raise SystemExit("catalog.json not found; run round_diagnose first")
    catalog = ClusterCatalog.from_dict(catalog_data)
    synth = None
    if a.use_synthesizer:
        from msh.externalize import TeacherComponentSynthesizer
        from msh.llm import ChatModel
        synth = TeacherComponentSynthesizer(ChatModel())
    ext = Externalizer(n_min=a.n_min, synthesizer=synth,
                       trigger_after=getattr(a, "trigger_after", 1))
    events = []
    candidates = []
    for cid, rec in catalog.clusters.items():
        if routing.get(cid) != "externalize":
            continue
        proposed = ext.propose(rec, a.round)
        if not proposed:
            events.append({"cluster": cid, "candidate": None, "accepted": False,
                           "reason": f"no_candidate_n_min_{a.n_min}_n_states_{rec.n_states}"})
            continue
        for cand in proposed:
            candidates.append(cand.to_dict())
            # one file per candidate, so component_accept can also be run on a
            # single candidate without tripping over the list format
            (rd / f"candidate_{cand.id}.json").write_text(
                json.dumps(cand.to_dict(), ensure_ascii=False, indent=1))
            events.append({"cluster": cid, "candidate": cand.id, "accepted": False,
                           "reason": "needs_component_acceptance" if cand.audit_ok else cand.audit_reason,
                           "audit_ok": cand.audit_ok})
    store.write_round_json(a.run_id, a.round, "harness_candidates.json", candidates)
    store.write_round_json(a.run_id, a.round, "harness_events.json", events)
    print(json.dumps({"run_id": a.run_id, "round": a.round,
                      "clusters": len(catalog.clusters), "routing_externalize":
                      sum(1 for v in routing.values() if v == "externalize"),
                      "candidates": len(candidates), "events": len(events)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
