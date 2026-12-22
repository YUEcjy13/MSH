"""Evaluate a matrix of (student LoRA alias x deployment harness).

Used for the 2x2 cells J(theta_t/H_t), J(theta_t/H0), J(theta_0/H_t),
J(theta_0/H0), and for component acceptance.  It assumes one vLLM server is
already serving all aliases (see scripts/eval_matrix.slurm).

Protocol features (2026-12-18):
  * ``--repeats k`` runs every task k times with distinct seeds and averages
    per task.  Sampling noise dominates the paired variance, so k is the
    cheapest power lever (see msh/power.py).
  * comparisons use a **cluster** bootstrap over scenarios/families, not over
    tasks, and report the implied minimum detectable effect.
  * when two aliases and two harnesses are present the full 2x2 is reported,
    including the interaction term I_t with its CI.
  * infrastructure errors (crashed episodes) are counted separately and abort
    the run by default, so they can never be silently scored as failures.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    ap.add_argument("--repeats", type=int, default=1,
                    help="rollouts per task per cell (>=4 recommended for acceptance tests)")
    ap.add_argument("--group-by", default="scenario", choices=["scenario", "task"],
                    help="cluster label for the bootstrap: scenario prefix (default) or task")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-infra-errors", action="store_true",
                    help="do not exit when an episode crashed for infrastructure reasons")
    ap.add_argument("--subgroups-file", default="",
                    help="JSON file mapping a subgroup name to a list of task ids, or a "
                         "plain list of ids (one group).  Every comparison is then also "
                         "reported per subgroup, so the mechanism (trained states) is not "
                         "hidden by the aggregate.")
    ap.add_argument("--primary", default="",
                    help="comparison key that is the pre-registered primary test "
                         "(e.g. 'theta1|H0 vs theta0|H0'); it is not corrected")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--rollout-dir", default="",
                    help="persist every episode here and resume from it")
    a = ap.parse_args()

    from msh.evaluation import (infra_error_count, per_task_success, task_groups,
                                trigger_stats, two_by_two_report)
    from msh.power import noise_report
    from msh.search import bootstrap_report
    from msh.stats import adjust_comparisons

    if a.task_ids:
        ids = [x for x in a.task_ids.split(",") if x]
    else:
        from msh.splits import load_splits
        ids = list(load_splits()[a.split])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    aliases = [x.strip() for x in a.aliases.split(",") if x.strip()]
    harnesses = [x.strip() for x in a.harnesses.split(",") if x.strip()]

    cells: dict[str, dict] = {}
    rates: dict[str, dict[str, float]] = {}
    total_infra = 0
    for alias in aliases:
        for hspec in harnesses:
            h = DeploymentHarness(harness_id="H0") if hspec == "H0" else DeploymentHarness.load(hspec)
            hname = hspec if hspec == "H0" else Path(hspec).stem
            rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed, model_name=alias)
            by_task = rb.rollout_repeats(ids, h, repeats=a.repeats, model_name=alias,
                                         out_dir=(f"{a.out}/rollouts/{alias}__{hname}"
                                                  if a.rollout_dir else None))
            n_infra = infra_error_count(by_task)
            total_infra += n_infra
            per_task = per_task_success(by_task)
            key = f"{alias}|{hname}"
            rates[key] = per_task
            cells[key] = {
                "alias": alias, "harness": hname, "repeats": a.repeats,
                "n_tasks_scored": len(per_task), "n_tasks_requested": len(ids),
                "n_infra_errors": n_infra,
                "tgc": (sum(per_task.values()) / len(per_task)) if per_task else None,
                # Without the firing rate a null cell cannot be interpreted:
                # "never fired" and "fired on every task" are different failures.
                "triggers": trigger_stats(by_task),
                "per_task_success": per_task,
            }
            (out / f"{alias}__{hname}.json").write_text(
                json.dumps(cells[key], ensure_ascii=False, indent=1))
            print(json.dumps({k: v for k, v in cells[key].items() if k != "per_task_success"},
                             ensure_ascii=False), flush=True)

    groups = None if a.group_by == "task" else {t: t.rsplit("_", 1)[0] for t in ids}

    # pairwise comparisons against every other cell on the common tasks
    comparisons = {}
    keys = sorted(rates)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            common = sorted(set(rates[ka]) & set(rates[kb]))
            if not common:
                continue
            xa = [rates[ka][t] for t in common]
            xb = [rates[kb][t] for t in common]
            labs = task_groups(common, groups)
            rep = bootstrap_report(xa, xb, groups=labs if a.group_by != "task" else None,
                                   n_boot=a.n_boot, seed=a.seed)
            comparisons[f"{ka} vs {kb}"] = {
                "delta": rep["delta"], "ci95": rep["ci95"], "se": rep["se"],
                "p_one_sided": rep["p_one_sided"], "n_tasks": rep["n"],
                "n_clusters": rep["n_clusters"], "resample_unit": rep["resample_unit"],
                "noise": noise_report({t: rates[ka][t] for t in common}, groups,
                                      {t: rates[kb][t] for t in common}),
            }

    comparisons = adjust_comparisons(comparisons, alpha=a.alpha, primary=a.primary or None)
    result = {"split": a.split, "repeats": a.repeats, "group_by": a.group_by,
              "alpha": a.alpha, "primary": a.primary or None,
              "cells": cells, "comparisons": comparisons,
              "n_infra_errors": total_infra}

    # Sub-group breakdown: the aggregate can hide the mechanism.  The MSH arm
    # was the textbook case -- -2.21pp on the 17 states that received repair
    # data and +6.67pp on the 15 that did not, weighting to exactly the +1.95pp
    # that was reported.  A subgroup file lets every run report the trained
    # states, the held-out states and the rest separately.
    if a.subgroups_file:
        sub = json.loads(Path(a.subgroups_file).read_text())
        if isinstance(sub, list):
            sub = {"group": sub}
        subgroups = {}
        for name, members in sub.items():
            mem = set(members)
            sel = [t for t in ids if t in mem]
            if not sel:
                continue
            per_cell = {}
            for key, rate in rates.items():
                got = [t for t in sel if t in rate]
                if not got:
                    continue
                per_cell[key] = {"n_tasks": len(got),
                                 "tgc": sum(rate[t] for t in got) / len(got)}
            subgroups[name] = {"n_tasks": len(sel), "cells": per_cell}
            for i, ka in enumerate(keys):
                for kb in keys[i + 1:]:
                    common = sorted(set(rates[ka]) & set(rates[kb]) & mem)
                    if not common:
                        continue
                    labs = task_groups(common, groups)
                    rep = bootstrap_report([rates[ka][t] for t in common],
                                           [rates[kb][t] for t in common],
                                           groups=labs if a.group_by != "task" else None,
                                           n_boot=a.n_boot, seed=a.seed)
                    subgroups[name].setdefault("comparisons", {})[f"{ka} vs {kb}"] = {
                        "delta": rep["delta"], "ci95": rep["ci95"], "se": rep["se"],
                        "p_one_sided": rep["p_one_sided"], "n_tasks": rep["n"],
                        "n_clusters": rep["n_clusters"]}
        result["subgroups"] = subgroups
        result["subgroups_file"] = a.subgroups_file

    if len(aliases) == 2 and len(harnesses) == 2:
        try:
            cell_map = {(c["alias"], c["harness"]): rates[k] for k, c in cells.items()}
            result["two_by_two"] = two_by_two_report(cell_map, groups=groups,
                                                     n_boot=a.n_boot, seed=a.seed)
        except ValueError as e:
            result["two_by_two_error"] = str(e)

    (out / "matrix.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

    if total_infra and not a.allow_infra_errors:
        print(f"ERROR: {total_infra} episode(s) crashed for infrastructure reasons; "
              "they are excluded from the scores but the run is incomplete.",
              file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
