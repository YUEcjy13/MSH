"""Seven-step MSH co-evolution round orchestrator.

The orchestrator is backend-agnostic: a ``RoundPipeline`` supplies diagnose,
model update, harness update, teaching update and 2×2 evaluation.  This keeps
the control flow and acceptance rules testable on CPU, while the GPU/teacher
implementations live in separate adapters.

No experiment is started here.  ``RoundRunner`` only writes manifests,
profiles, harness/teaching versions and cost ledgers when a pipeline is
actually supplied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

from msh.artifacts import ArtifactStore, RunManifest
from msh.budget import CostLedger
from msh.cluster import ClusterCatalog
from msh.harness import DeploymentHarness
from msh.profile import HelpProfile, ClusterStats
from msh.teaching import TeachingVersion


@dataclass
class RoundConfig:
    max_rounds: int = 5
    kappa_max: float = 0.5
    n_min: int = 3
    similarity_threshold: float = 0.55
    max_components: int = 3
    max_teaching_proposals: int = 3
    lam: float = 0.5
    min_accept_gain: float = 0.0
    stop_patience: int = 2
    # Deployable clusters whose externalization gain has not been measured yet
    # are routed as *candidates* so that the H stage can propose and then test
    # them.  Nothing enters H without passing the component acceptance gate, so
    # this flag controls candidate generation, not acceptance.
    allow_unmeasured_externalize: bool = True


@dataclass
class Diagnosis:
    catalog: ClusterCatalog
    profile: HelpProfile
    failures: list = field(default_factory=list)
    repairs: list[dict] = field(default_factory=list)
    cost: dict = field(default_factory=dict)


@dataclass
class ModelUpdate:
    theta_path: str = ""
    accepted: bool = False
    metrics: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    reason: str = ""


@dataclass
class HarnessUpdate:
    harness: DeploymentHarness
    accepted: bool = True
    events: list[dict] = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    reason: str = ""


@dataclass
class TeachingUpdate:
    version: TeachingVersion
    accepted: bool = True
    evaluation: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    reason: str = ""


@dataclass
class RoundEval:
    metrics: dict = field(default_factory=dict)
    per_task: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)


@dataclass
class RoundState:
    run_id: str
    round_index: int = 0
    theta_path: str = ""
    harness: DeploymentHarness = field(default_factory=DeploymentHarness)
    teaching: TeachingVersion = field(default_factory=TeachingVersion)
    profile: HelpProfile | None = None
    catalog: ClusterCatalog | None = None
    cost: CostLedger = field(default_factory=CostLedger)
    history: list[dict] = field(default_factory=list)


class RoundPipeline(Protocol):
    def diagnose(self, state: RoundState, cfg: RoundConfig) -> Diagnosis: ...
    def update_model(self, state: RoundState, diagnosis: Diagnosis,
                     routing: dict[str, str], cfg: RoundConfig) -> ModelUpdate: ...
    def update_harness(self, state: RoundState, diagnosis: Diagnosis,
                       routing: dict[str, str], model: ModelUpdate,
                       cfg: RoundConfig) -> HarnessUpdate: ...
    def update_teaching(self, state: RoundState, diagnosis: Diagnosis,
                        model: ModelUpdate, cfg: RoundConfig) -> TeachingUpdate: ...
    def evaluate(self, state: RoundState, cfg: RoundConfig) -> RoundEval: ...
    def should_stop(self, history: list[dict], cfg: RoundConfig) -> bool: ...


def _carry_profile(prev: HelpProfile | None, new: HelpProfile) -> None:
    """Carry cross-round fields from the previous profile into the new one.

    ``catalog.to_profile`` rebuilds the clusters from this round's repairs, so
    without this the learning curve, the measured externalization gain and the
    component/retention bookkeeping would be lost every round - and with them
    the triggers for pruning and for retrying rejected components.
    """
    if prev is None:
        return
    new.round = prev.round
    for name, c in new.clusters.items():
        old = prev.clusters.get(name)
        if old is None:
            continue
        c.history = list(old.history)
        if c.ext_gain is None:
            c.ext_gain = old.ext_gain
        if c.ext_gain_ci is None:
            c.ext_gain_ci = old.ext_gain_ci
        if not c.components:
            c.components = list(old.components)
        if c.retention is None:
            c.retention = old.retention


class RoundRunner:
    def __init__(self, store: ArtifactStore, config: RoundConfig | None = None):
        self.store = store
        self.cfg = config or RoundConfig()

    def _apply_cost(self, state: RoundState, cost: dict, arm: str, tag: str) -> None:
        if not cost:
            return
        if "teacher" in cost and isinstance(cost["teacher"], dict):
            state.cost.add_teacher_usage(cost["teacher"], arm=arm, tag=tag)
        for key in ("env_steps", "rollouts", "scorer_forwards", "scorer_tokens",
                    "train_gpu_seconds", "wall_seconds"):
            if key in cost:
                state.cost.add(arm=arm, tag=tag, **{key: cost[key]})

    def run_round(self, manifest: RunManifest, state: RoundState, pipeline: RoundPipeline) -> RoundState:
        idx = state.round_index
        rec = self.store.add_round(manifest, idx)
        rec.state = "running"
        self.store.update_manifest(manifest)

        diagnosis = pipeline.diagnose(state, self.cfg)
        _carry_profile(state.profile, diagnosis.profile)
        state.catalog, state.profile = diagnosis.catalog, diagnosis.profile
        self.store.write_round_json(state.run_id, idx, "catalog.json", diagnosis.catalog.to_dict())
        self.store.write_round_json(state.run_id, idx, "profile.json", state.profile.table(self.cfg.kappa_max))
        self._apply_cost(state, diagnosis.cost, "diagnose", "diagnose")

        routing = state.profile.route(
            self.cfg.kappa_max,
            allow_unmeasured_externalize=self.cfg.allow_unmeasured_externalize,
        )
        self.store.write_round_json(state.run_id, idx, "routing.json", routing)
        for name, route in routing.items():
            if name in state.profile.clusters:
                state.profile.clusters[name].route = route
        # Snapshot this round into the cross-round history (kappa curve).
        state.profile.end_round(self.cfg.kappa_max)

        model = pipeline.update_model(state, diagnosis, routing, self.cfg)
        self._apply_cost(state, model.cost, "model", "sft")
        self.store.write_round_json(state.run_id, idx, "model_update.json", asdict(model))
        # A rejected candidate must not advance the state: this is the rollback.
        if model.accepted and model.theta_path:
            state.theta_path = model.theta_path

        harness = pipeline.update_harness(state, diagnosis, routing, model, self.cfg)
        self._apply_cost(state, harness.cost, "harness", "externalize")
        self.store.write_round_json(state.run_id, idx, "harness.json", harness.harness.to_dict())
        self.store.write_round_json(state.run_id, idx, "harness_events.json", harness.events)
        if harness.accepted:
            state.harness = harness.harness

        teaching = pipeline.update_teaching(state, diagnosis, model, self.cfg)
        self._apply_cost(state, teaching.cost, "teaching", "teach")
        self.store.write_round_json(state.run_id, idx, "teaching.json", teaching.version.to_dict())
        self.store.write_round_json(state.run_id, idx, "teaching_events.json", teaching.events)
        # A rejected teaching proposal must not become the next round's G.
        if teaching.accepted:
            state.teaching = teaching.version

        evaluation = pipeline.evaluate(state, self.cfg)
        self._apply_cost(state, evaluation.cost, "eval", "eval")
        self.store.write_round_json(state.run_id, idx, "eval.json", {"metrics": evaluation.metrics,
                                                                    "per_task": evaluation.per_task})
        state.cost.save(self.store.round_dir(state.run_id, idx) / "costs.json")
        state.history.append({
            "round": idx,
            "routing": routing,
            "model": asdict(model),
            "harness": {"accepted": harness.accepted, "reason": harness.reason,
                        "components": [c.id for c in harness.harness.active()]},
            "teaching": {"accepted": teaching.accepted, "version": teaching.version.version},
            "eval": evaluation.metrics,
        })
        self.store.write_round_json(state.run_id, idx, "state.json", self._snapshot(state))
        accepted = model.accepted and harness.accepted and teaching.accepted
        self.store.finish_round(manifest, idx, "accepted" if accepted else "rolled_back",
                                evaluation.metrics)
        state.round_index = idx + 1
        return state

    def run(self, manifest: RunManifest, state: RoundState, pipeline: RoundPipeline) -> RoundState:
        while state.round_index < self.cfg.max_rounds:
            state = self.run_round(manifest, state, pipeline)
            if pipeline.should_stop(state.history, self.cfg):
                break
        self.store.write_json(state.run_id, "final_state.json", self._snapshot(state))
        return state

    @staticmethod
    def _snapshot(state: RoundState) -> dict:
        return {
            "run_id": state.run_id,
            "round_index": state.round_index,
            "theta_path": state.theta_path,
            "harness": state.harness.to_dict(),
            "teaching": state.teaching.to_dict(),
            "profile": None if state.profile is None else state.profile.table(),
            "history": state.history,
            "cost": state.cost.to_dict(),
        }
