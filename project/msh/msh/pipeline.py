"""Concrete MSH round pipeline, composed from injectable backends.

This module is the bridge between the full-framework control flow
(:mod:`msh.round`) and the existing GPU/teacher modules.  It deliberately
takes callables instead of importing vLLM/AppWorld directly, so the whole
seven-step loop can be unit-tested on CPU and the GPU adapters can be wired
without changing the method logic.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

from msh.cluster import RepairEvidence, build_catalog
from msh.externalize import (ComponentArchive, ComponentCandidate, EvalComparison,
                             Externalizer, TeacherComponentSynthesizer)
from msh.harness import DeploymentHarness
from msh.round import (Diagnosis, HarnessUpdate, ModelUpdate, RoundConfig, RoundEval,
                       RoundPipeline, RoundState, TeachingUpdate)
from msh.teaching_evolution import (TeachingEval, TeachingEvolution, TeacherProposer,
                                    diagnostics_from_repairs)
from msh.teaching import TeachingVersion
from msh.trace import Trajectory


@dataclass
class PipelineBackends:
    """All environment/model/teacher touch points used by the pipeline.

    The GPU implementation can supply these with AppWorld rollouts, vLLM
    repair/training/evaluation.  Tests supply fakes; no experiment is started
    by importing this module.
    """

    train_tasks: list[str] = field(default_factory=list)
    devval_tasks: list[str] = field(default_factory=list)
    rollout: Callable[[list[str], DeploymentHarness], list[Trajectory]] | None = None
    repair: Callable[[Trajectory], object] | None = None  # returns RepairResult
    train: Callable[[list[dict], dict[str, str], str], ModelUpdate] | None = None
    evaluate: Callable[[str, DeploymentHarness, str], dict] | None = None
    # Paired dev_sel comparison of (candidate_theta, base_theta); returns an
    # EvalComparison with gain and a paired bootstrap CI.
    accept_model: Callable[[str, str], EvalComparison] | None = None
    evaluate_candidate: Callable[[ComponentCandidate, str], EvalComparison] | None = None
    evaluate_prune: Callable[[str, str], EvalComparison] | None = None
    retention: Callable[[str, str], float | None] | None = None
    evaluate_teaching: Callable[[TeachingVersion, str], TeachingEval] | None = None
    teacher: object | None = None


class MSHPipeline(RoundPipeline):
    def __init__(self, backends: PipelineBackends, cfg: RoundConfig | None = None,
                 externalizer: Externalizer | None = None,
                 archive: ComponentArchive | None = None,
                 teaching_archive=None):
        self.b = backends
        self.cfg = cfg or RoundConfig()
        synth = TeacherComponentSynthesizer(backends.teacher) if backends.teacher is not None else None
        self.externalizer = externalizer or Externalizer(n_min=self.cfg.n_min, synthesizer=synth)
        self.archive = archive or ComponentArchive()
        self.teaching_archive = teaching_archive

    # ------------------------------------------------------------------
    def diagnose(self, state: RoundState, cfg: RoundConfig) -> Diagnosis:
        if self.b.rollout is None or self.b.repair is None:
            raise RuntimeError("diagnose requires rollout and repair backends")
        trajs = self.b.rollout(list(self.b.train_tasks), state.harness)
        # RolloutBackend returns as_completed order; sort before taking the
        # fixed failure panel so the cap is reproducible across runs.
        trajs = sorted(trajs, key=lambda t: t.task_id)
        failures = [t for t in trajs if not t.success]
        n_failures_total = len(failures)
        # Repairing every failure is too expensive for a full-train round on a
        # single GPU.  The MSH protocol uses a fixed failure-state panel; cap
        # it deterministically (manifest order) when MSH_MAX_REPAIR_FAILURES is set.
        max_failures = int(os.environ.get("MSH_MAX_REPAIR_FAILURES", "0"))
        if max_failures > 0:
            failures = failures[:max_failures]
        records: list[RepairEvidence] = []
        repairs: list[dict] = []
        # One crashed repair must not destroy hours of finished work: catch per
        # failure and checkpoint after every state.
        partial_path = os.environ.get("MSH_REPAIRS_PARTIAL", "")
        infra_errors = 0
        for t in failures:
            try:
                r = self.b.repair(t)
                d = r.to_json() if hasattr(r, "to_json") else dict(r)
            except Exception as e:  # keep the panel going
                infra_errors += 1
                d = {"task_id": t.task_id, "status": "error", "error": repr(e)[:300]}
            d.setdefault("task_id", t.task_id)
            repairs.append(d)
            records.append(RepairEvidence.from_repair_json(d, t.task_id))
            if partial_path:
                from pathlib import Path
                p = Path(partial_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(repairs, ensure_ascii=False))
        catalog = build_catalog(records, n_min=cfg.n_min, similarity_threshold=cfg.similarity_threshold)
        profile = catalog.to_profile(cfg.kappa_max)
        meter = getattr(self.b.teacher, "meter", None) if self.b.teacher is not None else None
        cost = {"env_steps": sum(len(t.steps) for t in trajs),
                "rollouts": len(trajs), "n_failures_total": n_failures_total,
                "n_repair_errors": infra_errors,
                "teacher": meter.as_dict() if meter is not None else {}}
        return Diagnosis(catalog=catalog, profile=profile, failures=failures, repairs=repairs, cost=cost)

    # ------------------------------------------------------------------
    def update_model(self, state: RoundState, diagnosis: Diagnosis,
                     routing: dict[str, str], cfg: RoundConfig) -> ModelUpdate:
        internal = {k for k, v in routing.items() if v == "internalize"}
        if not internal:
            return ModelUpdate(theta_path=state.theta_path, accepted=True, reason="no_internalize_clusters")
        if self.b.train is None:
            return ModelUpdate(theta_path=state.theta_path, accepted=False, reason="no_train_backend")

        # Cluster ids are not categories: a category can be split into
        # ``cat#2`` or merged into another cluster.  Use the catalog evidence
        # to map each repair back to the cluster that was actually routed.
        cluster_by_repair: dict[tuple[str, str], str] = {}
        catalog = getattr(diagnosis, "catalog", None)
        if catalog is not None:
            for cluster_id, cluster in catalog.clusters.items():
                for evidence in cluster.evidence:
                    cluster_by_repair[(str(evidence.task_id), evidence.category)] = cluster_id

        def cluster_id_for(repair: dict) -> str:
            key = (str(repair.get("task_id")), str(repair.get("category") or "unlocated"))
            return cluster_by_repair.get(key, key[1])

        reps = [r for r in diagnosis.repairs
                if routing.get(cluster_id_for(r), "defer") == "internalize"]
        if not reps:
            return ModelUpdate(theta_path=state.theta_path, accepted=True, reason="no_internalize_repairs")
        # The training backend owns the SFT data builder; bind the current
        # deployment harness and the repair-to-cluster mapping for §5.5 cleanup.
        # (The old code checked ``self.b.harness``, i.e. the pipeline's backend
        # container, where that attribute never exists.)
        train = self.b.train
        if hasattr(train, "harness"):
            train.harness = state.harness
        if hasattr(train, "cluster_by_task"):
            train.cluster_by_task = {
                str(r.get("task_id")): cluster_id_for(r) for r in reps
            }
        update = train(reps, routing, state.theta_path)

        # Optional paired dev_sel acceptance gate.  Without this hook a
        # successful training subprocess is not evidence that theta improved;
        # the candidate is rolled back (and its adapter path not advanced).
        if update.accepted and self.b.accept_model is not None:
            comparison = self.b.accept_model(update.theta_path, state.theta_path)
            gain = float(getattr(comparison, "gain", 0.0))
            ci = getattr(comparison, "ci", None)
            lower = float(ci[0]) if ci else gain
            if not (gain > cfg.min_accept_gain and lower > 0.0):
                return ModelUpdate(theta_path=state.theta_path, accepted=False,
                                   reason=("model acceptance failed: "
                                           f"gain={gain:.4f}, ci={ci}"),
                                   metrics={**update.metrics, "acceptance": {
                                       "gain": gain, "ci": ci}},
                                   cost=update.cost)
        return update

    # ------------------------------------------------------------------
    def update_harness(self, state: RoundState, diagnosis: Diagnosis,
                       routing: dict[str, str], model: ModelUpdate,
                       cfg: RoundConfig) -> HarnessUpdate:
        harness = DeploymentHarness.from_dict(state.harness.to_dict())
        events: list[dict] = []
        if state.catalog is None:
            return HarnessUpdate(harness, True, events, reason="no_catalog")
        for cluster, route in routing.items():
            if route != "externalize":
                continue
            rec = state.catalog.clusters.get(cluster)
            if rec is None:
                continue
            for cand in self.externalizer.propose(rec, state.round_index)[: cfg.max_components]:
                self.archive.add_candidate(cand, state.round_index)
                if not cand.audit_ok:
                    self.archive.reject(cand, f"audit:{cand.audit_reason}", state.round_index)
                    events.append({"cluster": cluster, "candidate": cand.id, "accepted": False,
                                   "reason": cand.audit_reason})
                    continue
                if self.b.evaluate_candidate is None:
                    events.append({"cluster": cluster, "candidate": cand.id, "accepted": False,
                                   "reason": "no_eval_backend"})
                    continue
                comp = self.b.evaluate_candidate(cand, model.theta_path)
                ok, why = Externalizer.decide(cand, comp, min_gain=cfg.min_accept_gain)
                if ok:
                    hc = self.archive.accept(cand, comp, state.round_index)
                    harness.add(hc)
                else:
                    self.archive.reject(cand, why, state.round_index,
                                        {"gain": comp.gain, "ci": comp.ci})
                events.append({"cluster": cluster, "candidate": cand.id, "accepted": ok, "reason": why,
                               "gain": comp.gain, "ci": comp.ci})

        # prune accepted components whose cluster has been internalized / retained
        for comp in list(harness.active()):
            if comp.source != "msh_externalized" or not comp.cluster:
                continue
            cluster_stats = state.profile.clusters.get(comp.cluster) if state.profile else None
            if cluster_stats is not None and cluster_stats.kappa_bar is not None and cluster_stats.kappa_bar <= cfg.kappa_max:
                retention = self.b.retention(comp.id, model.theta_path) if self.b.retention else None
                delta = self.b.evaluate_prune(comp.id, model.theta_path) if self.b.evaluate_prune else None
                dci = delta.ci if delta is not None else None
                ok, why = Externalizer.should_prune(dci, retention)
                if ok:
                    harness.prune(comp.id)
                    self.archive.prune(comp.id, why, state.round_index)
                    events.append({"component": comp.id, "pruned": True, "reason": why})
                else:
                    events.append({"component": comp.id, "pruned": False, "reason": why})
        # The update is accepted only when every candidate that was proposed was
        # actually evaluated.  A candidate that could not be measured must not
        # be reported as a harness change of this round.
        unverified = [e for e in events
                      if e.get("accepted") is False and e.get("reason") == "no_eval_backend"]
        accepted = not unverified
        reason = "" if accepted else f"{len(unverified)} candidate(s) could not be evaluated"
        return HarnessUpdate(harness, accepted, events, reason=reason)

    # ------------------------------------------------------------------
    def update_teaching(self, state: RoundState, diagnosis: Diagnosis,
                        model: ModelUpdate, cfg: RoundConfig) -> TeachingUpdate:
        if self.b.evaluate_teaching is None or self.b.teacher is None:
            return TeachingUpdate(state.teaching, accepted=False, reason="no_teaching_backend")
        old_eval = self.b.evaluate_teaching(state.teaching, "dev_val")
        if old_eval is None:
            return TeachingUpdate(state.teaching, accepted=False, reason="no_devval_eval")
        diag = diagnostics_from_repairs(diagnosis.repairs, cfg.kappa_max)
        proposer = TeacherProposer(self.b.teacher)

        def diagnose_fn(_version):
            return diag

        def propose_fn(version, d):
            return proposer.propose(version, d)

        def evaluate_fn(version):
            return self.b.evaluate_teaching(version, "dev_val")

        ev = TeachingEvolution(lam=cfg.lam, kappa_max=cfg.kappa_max,
                               min_gain=cfg.min_accept_gain)
        new_version, new_eval, history, archive = ev.step(
            state.teaching, old_eval, diagnose_fn, propose_fn, evaluate_fn,
            round_index=state.round_index, max_proposals=cfg.max_teaching_proposals,
            archive=self.teaching_archive,
        )
        self.teaching_archive = archive
        accepted = new_version.version != state.teaching.version
        return TeachingUpdate(new_version, accepted=accepted,
                              evaluation={"coverage": new_eval.coverage,
                                          "kappa_bar": new_eval.kappa_bar,
                                          "leak": new_eval.leak},
                              events=history,
                              reason="accepted" if accepted else "no_accepted_proposal")

    # ------------------------------------------------------------------
    def evaluate(self, state: RoundState, cfg: RoundConfig) -> RoundEval:
        if self.b.evaluate is None:
            return RoundEval(metrics={})
        h0 = DeploymentHarness(harness_id="H0")
        j_h0 = self.b.evaluate(state.theta_path, h0, "dev_sel")
        j_h = self.b.evaluate(state.theta_path, state.harness, "dev_sel")
        metrics = {"J_theta_H0": j_h0, "J_theta_H": j_h,
                   "delta": (j_h.get("tgc", 0.0) - j_h0.get("tgc", 0.0))}
        return RoundEval(metrics=metrics)

    # ------------------------------------------------------------------
    def should_stop(self, history: list[dict], cfg: RoundConfig) -> bool:
        if len(history) < cfg.stop_patience:
            return False
        recent = history[-cfg.stop_patience:]
        deltas = [float(h.get("eval", {}).get("delta", 0.0)) for h in recent]
        return all(d <= 0.0 for d in deltas)
