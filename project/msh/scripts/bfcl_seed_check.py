"""CPU-only check of the BFCL hint assignment (work order 2026-12-30c, subtask A').

Three things must hold before any GPU time is spent:

  1. same task inside a group -- the mistake the previous seed patch would have
     made.  ``np.repeat`` is what guarantees this, and it must not be touched.
  2. within-group heterogeneity -- ``hint_uniform_within_group < 1.0``; in
     balanced mode every group must be exactly 4 hinted / 4 clean.
  3. a healthy overall hinted proportion, in [0.35, 0.65].

Runs entirely on CPU: building the env starts ray actors, reads the BFCL data
and calls reset(), which needs no model.

Usage:
  python -m scripts.bfcl_seed_check [--prompts 4] [--g 8] [--mode balanced|random]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

MSH = Path(__file__).resolve().parents[3]
REPO = MSH / "third_party/EnvAsScaffold"
BFCL_ROOT = REPO / "agent_system/environments/env_package/bfcl/berkeley_function_call_leaderboard"
for p in (str(MSH / "project/msh/scripts/_gymshim"), str(REPO), str(MSH / "project/msh"), str(BFCL_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--mode", default="balanced", choices=["balanced", "random"])
    ap.add_argument("--categories", nargs="*", default=["multi_turn_base"])
    ap.add_argument("--out", default="runs/hijack_rl/bfcl_seed_check.json")
    args = ap.parse_args()

    from omegaconf import OmegaConf
    from agent_system.environments.env_manager import make_envs
    cfg = OmegaConf.create({
        "env": {"env_name": "bfcl_diversev3", "seed": 0, "max_steps": 20,
                "rollout": {"n": args.g},
                "resources_per_worker": {"num_cpus": 0.1},
                "bfcl": {"diverse_mode": args.mode, "categories": args.categories}},
        "data": {"train_batch_size": args.prompts, "val_batch_size": 1},
    })
    mgr, val = make_envs(cfg)
    report = {"mode": args.mode, "prompts": args.prompts, "g": args.g, "trials": []}
    try:
        for trial in range(3):
            _obs, infos = mgr.reset()
            ids = [i["id"] for i in infos]
            flags = [bool(i["is_diverse"]) for i in infos]
            groups_ids = [ids[i:i + args.g] for i in range(0, len(ids), args.g)]
            groups_flags = [flags[i:i + args.g] for i in range(0, len(flags), args.g)]
            same_task = all(len(set(g)) == 1 for g in groups_ids)
            uniform = sum(1 for g in groups_flags if len(set(g)) == 1) / len(groups_flags)
            per_group = [sum(g) for g in groups_flags]
            report["trials"].append({
                "trial": trial, "same_task_within_group": same_task,
                "hint_uniform_within_group": uniform,
                "hint_per_group": per_group,
                "hint_traj_frac": sum(flags) / len(flags),
                "ids": [g[0] for g in groups_ids],
            })
            mgr.envs.set_training_step(trial + 2)
    finally:
        mgr.close(); val.close()

    t = report["trials"]
    checks = {
        "same_task_within_group": all(x["same_task_within_group"] for x in t),
        "heterogeneous_within_group": all(x["hint_uniform_within_group"] < 1.0 for x in t),
        "balanced_4_4": (all(all(c == args.g // 2 for c in x["hint_per_group"]) for x in t)
                         if args.mode == "balanced" else None),
        "hint_frac_in_band": all(0.35 <= x["hint_traj_frac"] <= 0.65 for x in t),
    }
    report["checks"] = checks
    report["pass"] = all(v for v in checks.values() if v is not None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({"mode": args.mode, "checks": checks, "pass": report["pass"],
                      "per_group": [x["hint_per_group"] for x in t],
                      "hint_frac": [round(x["hint_traj_frac"], 3) for x in t]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
