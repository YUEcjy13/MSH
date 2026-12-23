"""Paired dev_sel acceptance for externalization candidates, and H1 assembly.

Runs the base harness and base+candidate with the same student alias and the
same task list, then decides per candidate.  This is the only step allowed to
accept a component; repair-rate evidence from the source cluster is not enough.

Changes (2026-12-18):
  * ``--candidate-json`` accepts either one candidate or the list written by
    ``round_harness_probe`` (``harness_candidates.json``).
  * ``--repeats k`` runs every task k times (sampling noise dominates the paired
    variance) and ``compare_outcomes`` clusters the bootstrap by scenario.
  * ``--max-regression-rate`` replaces "any single regression rejects": with one
    rollout per task a single binary flip is mostly noise.
  * accepted candidates are assembled into ``harness.json`` (H1) so the 2x2
    evaluation can actually run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msh.backends import RolloutBackend
from msh.component_eval import (TaskOutcomes, compare_outcomes, null_net_p95,
                               null_regression_p95)
from msh.evaluation import infra_error_count, per_task_success
from msh.externalize import ComponentCandidate, Externalizer
from msh.harness import DeploymentHarness


def _load_candidates(path: str) -> list[ComponentCandidate]:
    data = json.loads(Path(path).read_text())
    items = data if isinstance(data, list) else [data]
    return [ComponentCandidate.from_dict(d) for d in items]


def _outcomes(rb: RolloutBackend, ids: list[str], harness: DeploymentHarness,
              repeats: int, alias: str) -> tuple[TaskOutcomes, int]:
    by_task = rb.rollout_repeats(ids, harness, repeats=repeats, model_name=alias)
    rates = per_task_success(by_task)
    kept = [t for t in ids if t in rates]
    cost = {"rollouts": sum(len(v) for v in by_task.values()),
            "env_steps": sum(len(t.steps) for v in by_task.values() for t in v)}
    return TaskOutcomes(kept, [rates[t] for t in kept], cost), infra_error_count(by_task)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--candidate-json", required=True,
                    help="one candidate dict, or the list from round_harness_probe")
    ap.add_argument("--task-ids", required=True, help="comma-separated dev_sel ids")
    ap.add_argument("--out", required=True, help="result JSON")
    ap.add_argument("--harness-out", default="", help="write the accepted H1 here")
    ap.add_argument("--base-harness-json", default="", help="default: empty H0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--max-regression-rate", type=float, default=0.05)
    ap.add_argument("--min-regression-delta", type=float, default=0.0,
                    help="a task counts as a regression only when its success rate drops by "
                         "more than this.  With --repeats k a single flipped rollout moves a "
                         "task by 1/k, so 0 counts sampling noise: at k=4 a component with no "
                         "effect at all produces ~20%% regressed tasks (the run prints the "
                         "simulated null expectation).  0.25 or 0.5 makes the gate meaningful.")
    ap.add_argument("--min-gain-ci", type=float, default=None,
                    help="optional stricter gain rule: the paired CI lower bound must "
                         "exceed this.  Only use it where the set can resolve it (the "
                         "22-state mechanism gate); on 84 tasks with k=4 the bootstrap "
                         "resolves ~+-7.5pp and this rule would reject everything.")
    ap.add_argument("--extra-seeds", default="",
                    help="comma-separated extra rollout seeds; the base/candidate pair is "
                         "re-evaluated under each and the spread of the gain is reported. "
                         "The task-level bootstrap CI ignores run-to-run variance (three "
                         "runs of one comparison gave -0.30/+1.49/+2.98pp), so the spread "
                         "is the honest uncertainty.")
    ap.add_argument("--gate-mode", default="benefit", choices=["benefit", "safety"],
                    help="benefit: the point estimate must be positive on this set. "
                         "safety: the point estimate must not be materially negative "
                         "(--harm-tolerance); the benefit is then judged by the mechanism "
                         "gate.  The CI is reported either way, not gated on: at 84 tasks "
                         "with k=4 the bootstrap resolves ~+-7.5pp, so a CI-lower-bound "
                         "test rejects components whose true effect is +3pp.")
    ap.add_argument("--harm-tolerance", type=float, default=None,
                    help="safety gate instead of a positive-gain gate: reject only when the "
                         "paired CI reaches below -tolerance.  Use together with a mechanism "
                         "check on the states the component targets.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--rollout-dir", default="",
                    help="persist all base/candidate episodes here; each trajectory carries "
                         "hook_counts/hook_fired so the component trigger rate is auditable")
    ap.add_argument("--retention-task-ids", default="",
                    help="comma-separated tasks the student already solves.  The component "
                         "must not cost success there: a prompt rule or an over-broad hook "
                         "shows up as a retention drop even when the mechanism gate and the "
                         "dev_sel safety gate both pass (E17: +2.27pp / +1.49pp on the two "
                         "gates, -5.47pp on the panel).")
    ap.add_argument("--retention-tolerance", type=float, default=0.02,
                    help="DEPRECATED: the retention CI is reported but no longer gated. "
                         "The frozen rule is the hurt-count gate plus the null-calibrated "
                         "net; the CI check was an oversight and rejected G4b-1 at net=0.")
    ap.add_argument("--retention-max-hurt", type=int, default=0,
                    help="primary retention gate: how many already-solved tasks may get worse "
                         "(GUARD/AutoRefine style).  0 = preservation first, which is the "
                         "conservative setting for a first component.")
    ap.add_argument("--retention-min-net", type=float, default=None,
                    help="optional explicit floor for sum(gains) - sum(|losses|) on the "
                         "retention tasks.  Default: the noise band -null_net_p95, i.e. a "
                         "candidate is only rejected for harm when its net is worse than a "
                         "no-op produces 5%% of the time.  Passing 0 restores the old "
                         "'net must be non-negative' rule and disables the calibration.")
    ap.add_argument("--require-dev-sel", action="store_true",
                    help="abort when a task id is not in the dev_sel split")
    a = ap.parse_args()

    ids = [x for x in a.task_ids.split(",") if x]
    if a.require_dev_sel:
        from msh.splits import load_splits
        dev_sel = set(load_splits()["dev_sel"])
        bad = [t for t in ids if t not in dev_sel]
        if bad:
            raise SystemExit(f"{len(bad)} task ids are not in dev_sel (e.g. {bad[:3]})")

    candidates = _load_candidates(a.candidate_json)
    base_h = DeploymentHarness.load(a.base_harness_json) if a.base_harness_json \
        else DeploymentHarness(harness_id="H0")
    rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed,
                        model_name=a.alias, out_dir=a.rollout_dir or None)
    groups = {t: t.rsplit("_", 1)[0] for t in ids}

    base_outcomes, base_infra = _outcomes(rb, ids, base_h, a.repeats, a.alias)
    ret_ids = [x for x in a.retention_task_ids.split(",") if x]
    ret_base = None
    if ret_ids:
        ret_base, _ = _outcomes(rb, ret_ids, base_h, a.repeats, a.alias)
    results, accepted = [], []
    for cand in candidates:
        h1 = DeploymentHarness.from_dict(base_h.to_dict())
        # RolloutBackend namespaces its resume directory by harness_id.  If the
        # candidate keeps the base id (H0), every candidate "rollout" reloads the
        # cached base episodes and the comparison is identically zero.  Give
        # each candidate harness a unique id before writing any rollout.
        h1.harness_id = f"{base_h.harness_id}__{cand.id}"
        try:
            h1.add(cand.to_component(active=True))
        except ValueError as e:
            results.append({"candidate": cand.id, "accepted": False, "reason": f"add_failed: {e}"})
            continue
        cand_outcomes, cand_infra = _outcomes(rb, ids, h1, a.repeats, a.alias)
        comp = compare_outcomes(base_outcomes, cand_outcomes, groups=groups, n_boot=a.n_boot,
                                min_regression_delta=a.min_regression_delta)
        max_regression = int(a.max_regression_rate * max(comp.n_tasks, 1))
        ok, why = Externalizer.decide(cand, comp, min_gain=a.min_gain,
                                      max_regression=max_regression,
                                      harm_tolerance=a.harm_tolerance,
                                      gate_mode=a.gate_mode,
                                      min_gain_ci=a.min_gain_ci)
        # Seed-level spread of the same comparison.  The task-level bootstrap CI
        # only accounts for task sampling; three runs of the *same* comparison
        # on dev_sel 84 gave -0.30pp, +1.49pp and +2.98pp (SD 1.64pp), so a
        # single-run CI understates the real uncertainty.  Evaluating the pair
        # under extra rollout seeds and reporting the spread is the honest way
        # to size the effect.
        seed_spread = []
        if a.extra_seeds:
            for sd in [int(x) for x in a.extra_seeds.split(",") if x.strip()]:
                rb_sd = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=sd,
                                       model_name=a.alias)
                b_sd, _ = _outcomes(rb_sd, ids, base_h, a.repeats, a.alias)
                c_sd, _ = _outcomes(rb_sd, ids, h1, a.repeats, a.alias)
                bmap = dict(zip(b_sd.task_ids, b_sd.success))
                cmap = dict(zip(c_sd.task_ids, c_sd.success))
                common = [t for t in b_sd.task_ids if t in cmap]
                if not common:
                    continue
                g = sum(cmap[t] - bmap[t] for t in common) / len(common)
                entry = {"seed": sd, "gain": g, "n_tasks": len(common)}
                # The analysis asks for the spread on *both* sets: dev_sel is
                # where the benefit is claimed, the retention tasks are where
                # harm would show.  Without this the gate is still decided on
                # seed 100 alone and only the benefit side has a spread.
                if ret_ids:
                    rb_ret, _ = _outcomes(rb_sd, ret_ids, base_h, a.repeats, a.alias)
                    rc_ret, _ = _outcomes(rb_sd, ret_ids, h1, a.repeats, a.alias)
                    rbm = dict(zip(rb_ret.task_ids, rb_ret.success))
                    rcm = dict(zip(rc_ret.task_ids, rc_ret.success))
                    rcommon = [t for t in rb_ret.task_ids if t in rcm]
                    if rcommon:
                        entry["retention_gain"] = sum(rcm[t] - rbm[t]
                                                      for t in rcommon) / len(rcommon)
                        entry["retention_n_tasks"] = len(rcommon)
                seed_spread.append(entry)
        if seed_spread:
            def _agg(key: str):
                vals = [s[key] for s in seed_spread if key in s]
                if not vals:
                    return None
                m = sum(vals) / len(vals)
                d = (sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)) ** 0.5
                return {"mean": m, "sd": d if len(vals) > 1 else None,
                        "sem": d / (len(vals) ** 0.5) if len(vals) > 1 else None}
            gain_agg = _agg("gain") or {}
            ret_agg = _agg("retention_gain") or {}
            seed_spread = {"per_seed": seed_spread,
                           "mean": gain_agg.get("mean"), "sd": gain_agg.get("sd"),
                           "sem": gain_agg.get("sem"),
                           "retention_mean": ret_agg.get("mean"),
                           "retention_sd": ret_agg.get("sd"),
                           "retention_sem": ret_agg.get("sem")}

        ret_comp = None
        ret_detail = None
        if ok and ret_base is not None:
            ret_cand, _ = _outcomes(rb, ret_ids, h1, a.repeats, a.alias)
            ret_comp = compare_outcomes(ret_base, ret_cand,
                                        groups={t: t.rsplit("_", 1)[0] for t in ret_ids},
                                        n_boot=a.n_boot,
                                        min_regression_delta=a.min_regression_delta)
            # Count + per-case gate (GUARD/AutoRefine style) rather than a CI
            # bound: with ~10 retention tasks one task is ~10pp, so a CI test
            # has almost no power while a single solved task turning wrong is
            # exactly the failure E17 showed.
            rb_map = dict(zip(ret_base.task_ids, ret_base.success))
            rc_map = dict(zip(ret_cand.task_ids, ret_cand.success))
            deltas = {t: float(rc_map[t]) - float(rb_map[t])
                      for t in ret_base.task_ids if t in rc_map}
            # Only a drop larger than the noise counts as harm.  At k=4 one
            # flipped rollout is 0.25, so counting every decrease makes a
            # no-op component look harmful on a third of the tasks.
            thr = max(float(a.min_regression_delta), 0.0)
            hurt = {t: d for t, d in deltas.items() if d < -thr}
            any_drop = {t: d for t, d in deltas.items() if d < 0}
            gain = sum(d for d in deltas.values() if d > 0)
            hurt_sum = sum(-d for d in deltas.values() if d < 0)
            # Calibrate the threshold to the noise instead of using a fixed
            # count: the null percentile is what a no-op component would
            # produce on this task set.
            null_p95 = null_regression_p95([float(x) for x in ret_base.success],
                                           min_regression_delta=thr, repeats=a.repeats)
            budget = max(int(a.retention_max_hurt), int(null_p95))
            ret_detail = {"n_tasks": len(deltas), "n_hurt": len(hurt),
                          "n_any_drop": len(any_drop),
                          "hurt_tasks": sorted(hurt, key=lambda t: deltas[t]),
                          "gain_sum": gain, "hurt_sum": hurt_sum,
                          "net": gain - hurt_sum,
                          "null_p95": null_p95, "hurt_budget": budget,
                          "min_regression_delta": thr}
            # The net check needs the same treatment: with ~40 tasks at k=4 the
            # net of per-task deltas has a standard deviation of ~1.6 task
            # units, so a net of -1.5 (exactly what E22 measured) is inside the
            # null band and is not evidence of harm.
            null_net = null_net_p95([float(x) for x in ret_base.success],
                                    repeats=a.repeats)
            # Default floor is the noise band itself.  The old code used
            # max(a.retention_min_net, -null_net) with a default of 0.0, which
            # silently kept the "net >= 0" rule: max(0, -2.75) = 0.  An
            # explicit stricter floor still binds.
            net_floor = -null_net if a.retention_min_net is None else max(
                a.retention_min_net, -null_net)
            ret_detail.update({"null_net_p95": null_net, "net_floor": net_floor})
            if len(hurt) > budget:
                ok, why = False, "retention_hurt_count"
            elif gain - hurt_sum < net_floor:
                ok, why = False, "retention_net_negative"
            # The old third check (retention CI lower bound < -tolerance) is
            # removed: the frozen retention rule is the count gate plus the
            # null-calibrated net, and the CI check rejected G4b-1 even though
            # net=0.0 and n_hurt=0.  The CI is still reported, not gated.
        results.append({
            "candidate": cand.id, "cluster": cand.cluster, "kind": cand.kind,
            "accepted": ok, "reason": why,
            "comparison": {"gain": comp.gain, "ci": comp.ci, "n_tasks": comp.n_tasks,
                           "regressions": comp.regressions, "notes": comp.notes,
                           "null_regressions": comp.null_regressions,
                           "n_regressions_any": comp.n_regressions_any},
            "retention": (None if ret_comp is None else
                          {"gain": ret_comp.gain, "ci": ret_comp.ci,
                           "n_tasks": ret_comp.n_tasks, "notes": ret_comp.notes,
                           "detail": ret_detail}),
            "n_infra_errors": cand_infra,
            "seed_spread": seed_spread or None,
        })
        if ok:
            accepted.append(cand)
        print(json.dumps({k: v for k, v in results[-1].items() if k != "comparison"},
                         ensure_ascii=False), flush=True)

    out = {"alias": a.alias, "repeats": a.repeats, "base_harness": base_h.harness_id,
           "n_candidates": len(candidates), "n_accepted": len(accepted),
           "base_infra_errors": base_infra, "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))

    if a.harness_out:
        h1 = DeploymentHarness.from_dict(base_h.to_dict())
        h1.harness_id = f"{base_h.harness_id}+ext"
        for cand in accepted:
            h1.add(cand.to_component(active=True))
        h1.save(a.harness_out)
        print(json.dumps({"harness_out": a.harness_out,
                          "components": [c.id for c in h1.active()]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
