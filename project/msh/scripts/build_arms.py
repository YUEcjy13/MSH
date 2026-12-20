"""Materialise the SFT dataset of every arm from one shared repair run.

Typical use after a full-ladder diagnosis:

  python -m scripts.build_arms --repairs runs/<run>/round_000/repairs.json \
      --warmstart data/sft/b2_warmstart.jsonl --out-dir runs/<run>/arms \
      --arms warm_only,msh,L0,L1,L2,L3,L4,random,keep_help --equal-budget

Every arm reads the same repair records, so the arms are paired by
construction; ``--equal-budget`` pads the warm-start portion so that all arms
carry the same supervised budget (otherwise an arm with more repair data also
gets more optimizer steps).

For a large panel, building all arms in one process can exhaust memory.  Run
``--budget-only`` once to get the target, then build each arm (or a small
group) with ``--target-chars <target>`` so every process starts fresh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", required=True, help="repairs.json from round_diagnose")
    ap.add_argument("--warmstart", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arms", default="warm_only,msh,L0,L1,L2,L3,L4,random,keep_help")
    ap.add_argument("--tw", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--kappa-max", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--equal-budget", action="store_true",
                    help="pad every arm to the largest arm's supervised budget")
    ap.add_argument("--target-chars", type=int, default=0,
                    help="use a precomputed equal-budget target (skips the probe pass; "
                         "needed when arms are built in separate processes to bound memory)")
    ap.add_argument("--budget-only", action="store_true",
                    help="run the probe pass, print the equal-budget target, then stop")
    ap.add_argument("--no-repair-only", action="store_true")
    ap.add_argument("--view", default=None, choices=["repair_only", "repair_suffix", "full"],
                    help="training view of a repair record (default repair_only). "
                         "repair_suffix also supervises the successful continuation, which "
                         "the S3/P0 panel showed is needed to actually finish the task.")
    ap.add_argument("--kappa-metric", default="per_token", choices=["per_token", "total"],
                    help="what the kappa-driven arms minimise and gate on. 'total' is the "
                         "sequence-level kappa of eq. (1): the probability of emitting the "
                         "action at temperature 1.0 is exp(-kappa_total), so a per-token "
                         "gate of 0.5 admits 500-token actions that can never be emitted "
                         "(8 of the 17 S3 msh records were exactly that).")
    ap.add_argument("--action-only", action="store_true",
                    help="supervise only the code block of each repair segment, leaving "
                         "the teacher's thought text free.  CoT-Proxy (2611.33148, "
                         "AppWorld + Qwen3-4B) measured that keeping the teacher's visible "
                         "text drops the action-only variant below the untrained model, "
                         "while cropping to the parsed action gains ~10pp.")
    ap.add_argument("--kappa-total-max", type=float, default=None,
                    help="drop a state whose selected level has sequence-level kappa above "
                         "this (3.0 ~ 5%% emission probability)")
    ap.add_argument("--repair-share", type=float, default=None,
                    help="fixed-budget mode: repeat the repair records until they cover "
                         "this fraction of the supervised budget and subsample the "
                         "warm-start part to fill the rest (msh.arms.allocate_budget). "
                         "Appending 17 repair-only records is ~1% of the budget, which a "
                         "1-epoch LoRA cannot act on; the share is the dose. Needs "
                         "--target-chars or --equal-budget.")
    a = ap.parse_args()

    from msh.arms import ARMS, build_arm_dataset

    view = a.view or ("full" if a.no_repair_only else "repair_only")
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    unknown = [x for x in arms if x not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}; known: {ARMS}")

    repairs = json.loads(Path(a.repairs).read_text())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    target = a.target_chars or None
    if a.repair_share is not None and target is None and not a.equal_budget:
        raise SystemExit("--repair-share needs --target-chars or --equal-budget "
                         "(the budget must be fixed for the share to mean anything)")
    if a.repair_share is not None and target is None and "warm_only" not in arms:
        # The fixed-mix target is the warm-start natural budget.  If warm_only
        # is not in the arm list there is nothing to measure it from; refusing
        # is safer than silently falling back to an unbudgeted mixture.
        raise SystemExit("--repair-share with --equal-budget needs warm_only in --arms; "
                         "otherwise pass --target-chars explicitly")
    if a.equal_budget and target is None:
        # first pass: measure each arm's natural budget
        totals = {}
        for arm in arms:
            s = build_arm_dataset(arm, repairs, a.warmstart, out / arm / "probe.jsonl",
                                  tw=a.tw, seed=a.seed, kappa_max=a.kappa_max,
                                  max_steps=a.max_steps,
                                  repair_only=not a.no_repair_only,
                                  view=view, kappa_metric=a.kappa_metric,
                                  kappa_total_max=a.kappa_total_max,
                                  action_only=a.action_only)
            totals[arm] = s["budget"]["supervised_chars_total"]
            print(json.dumps({"probe_arm": arm, "natural_chars": totals[arm],
                              "n_states": s.get("n_states_selected"),
                              "n_records": s.get("n_records")}, ensure_ascii=False), flush=True)
            (out / arm / "probe.jsonl").unlink(missing_ok=True)
            (out / arm / "probe.jsonl.summary.json").unlink(missing_ok=True)
        # In fixed-mix mode the budget is the warm-start budget, not the largest
        # arm's: the repair part has to be *paid for* by dropping warm-start
        # records, otherwise the share is not a share of anything.
        target = (totals.get("warm_only") if a.repair_share is not None
                  else max(totals.values()) if totals else None)
        print(json.dumps({"equal_budget_target": target, "natural": totals,
                          "mode": "fixed_mix" if a.repair_share is not None else "pad"},
                         ensure_ascii=False))
    elif target is not None:
        print(json.dumps({"equal_budget_target": target, "source": "precomputed"}, ensure_ascii=False))
    if a.budget_only:
        return

    summaries = {}
    for arm in arms:
        s = build_arm_dataset(arm, repairs, a.warmstart, out / arm / "mix.jsonl",
                              tw=a.tw, seed=a.seed, kappa_max=a.kappa_max,
                              target_chars=target, max_steps=a.max_steps,
                              repair_only=not a.no_repair_only,
                              repair_share=a.repair_share, view=view,
                              kappa_metric=a.kappa_metric,
                              kappa_total_max=a.kappa_total_max,
                              action_only=a.action_only)
        summaries[arm] = s
        print(json.dumps({k: v for k, v in s.items() if k != "budget"}, ensure_ascii=False))
    (out / "arms_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
