"""Offline trigger audit for externalization candidates (no GPU, no rollouts).

Run this **before** ``component_accept``: a component whose pattern also fires on
the observations of trajectories the student already solves is a global rule in
disguise, and the acceptance run will only discover that after paying for two
full eval passes.  E17's accepted component fired on 21-33 of 32 tasks and cost
5.5pp on the panel, mostly on tasks theta0 could already do.

  python -m scripts.audit_trigger \
      --candidates runs/b2/s3/ext_accept/candidates.json \
      --fail-rollouts runs/b2/s3/panel_msh_warm_s100/rollouts \
      --success-rollouts runs/b2/warm/seed100 \
      --max-success-fire-rate 0.10 --min-lift 2.0 --out runs/b2/s3/ext_accept/trigger_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True,
                    help="candidate dict or the list written by round_harness_probe")
    ap.add_argument("--fail-rollouts", nargs="+", required=True,
                    help="trajectory json files/directories of failed rollouts")
    ap.add_argument("--success-rollouts", nargs="+", required=True,
                    help="trajectory json files/directories of successful rollouts "
                         "(the retention side: what the component must not disturb)")
    ap.add_argument("--max-success-fire-rate", type=float, default=0.10)
    ap.add_argument("--min-lift", type=float, default=2.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from msh.triggers import (audit_candidates, load_observations,
                              load_trajectory_observations)

    data = json.loads(Path(a.candidates).read_text())
    cands = data if isinstance(data, list) else [data]
    fail_texts = load_observations(a.fail_rollouts, only_success=False)
    succ_texts = load_observations(a.success_rollouts, only_success=True)
    if not fail_texts or not succ_texts:
        raise SystemExit(f"need observations on both sides (fail={len(fail_texts)}, "
                         f"success={len(succ_texts)}); check the rollout paths")
    fail_trajs = load_trajectory_observations(a.fail_rollouts, only_success=False)
    succ_trajs = load_trajectory_observations(a.success_rollouts, only_success=True)

    res = audit_candidates(cands, fail_texts, succ_texts,
                           max_success_rate=a.max_success_fire_rate, min_lift=a.min_lift,
                           fail_trajs=fail_trajs, success_trajs=succ_trajs)
    for r in res:
        print(json.dumps(r, ensure_ascii=False))
    n_ok = sum(1 for r in res if r["ok"])
    print(json.dumps({"n_candidates": len(res), "n_ok": n_ok,
                      "n_fail_obs": len(fail_texts), "n_success_obs": len(succ_texts)},
                     ensure_ascii=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
