"""Cluster-seeded externalization of deployment-harness components.

This is deliberately **not** a global prompt search.  A candidate may only be
born from a failure cluster's validated minimal help; it must carry provenance,
a state-local trigger and a deployment-information audit.  Acceptance is
measured on the full dev_sel set, and components can be pruned or retried.

GEPA-style search (``msh.search``) is used only for structural components and
for teaching-harness templates, not as a replacement for this pipeline.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from msh.cluster import ClusterRecord
from msh.harness import Acceptance, Component, Provenance, Scope, Trigger


@dataclass
class EvalComparison:
    """Result of a paired dev_sel comparison for one candidate."""

    gain: float
    ci: list[float]
    n_tasks: int = 0
    regressions: list[str] = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    notes: str = ""
    # noise floor of the regression gate: how many tasks a component with no
    # effect at all would push below the base arm at this k (see
    # component_eval.null_regressions)
    null_regressions: float = 0.0
    n_regressions_any: int = 0


@dataclass
class ComponentCandidate:
    id: str
    cluster: str
    kind: str
    text: str
    trigger: Trigger
    scope: Scope = field(default_factory=Scope)
    provenance: Provenance = field(default_factory=Provenance)
    audit_ok: bool = True
    audit_reason: str = ""
    notes: str = ""
    # Mechanism-level configuration (e.g. {"before_action": {...}}).  Without
    # this field a candidate could not declare a pre-execution validator at
    # all: to_component() used to drop everything except the note.
    meta: dict = field(default_factory=dict)

    def to_component(self, active: bool = False) -> Component:
        return Component(
            id=self.id,
            kind=self.kind,
            text=self.text,
            cluster=self.cluster,
            source="msh_externalized",
            active=active,
            trigger=self.trigger,
            scope=self.scope,
            provenance=self.provenance,
            meta={**(self.meta or {}), "candidate_notes": self.notes},
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ComponentCandidate":
        d = dict(d)
        d["trigger"] = Trigger(**d.get("trigger", {}))
        d["scope"] = Scope(**d.get("scope", {}))
        d["provenance"] = Provenance(**d.get("provenance", {}))
        return cls(**d)


@dataclass
class ArchiveEvent:
    round: int
    event: str  # proposed | accepted | rejected | pruned | retried
    component_id: str
    cluster: str = ""
    reason: str = ""
    metrics: dict = field(default_factory=dict)


class ComponentArchive:
    """Accepted / rejected / pruned components with enough context to retry."""

    def __init__(self):
        self.candidates: dict[str, ComponentCandidate] = {}
        self.accepted: dict[str, Component] = {}
        self.rejected: dict[str, dict] = {}
        self.pruned: dict[str, dict] = {}
        self.events: list[ArchiveEvent] = []

    def add_candidate(self, candidate: ComponentCandidate, round_index: int = 0) -> None:
        self.candidates[candidate.id] = candidate
        self.events.append(ArchiveEvent(round_index, "proposed", candidate.id, candidate.cluster))

    def accept(self, candidate: ComponentCandidate, comparison: EvalComparison, round_index: int = 0) -> Component:
        comp = candidate.to_component(active=True)
        comp.acceptance = Acceptance(
            accepted=True,
            gain=comparison.gain,
            gain_ci=list(comparison.ci),
            regressions=list(comparison.regressions),
            cost=dict(comparison.cost),
            reason=comparison.notes,
            round=round_index,
        )
        self.accepted[comp.id] = comp
        self.events.append(ArchiveEvent(round_index, "accepted", comp.id, comp.cluster,
                                        metrics={"gain": comparison.gain, "ci": comparison.ci}))
        return comp

    def reject(self, candidate: ComponentCandidate, reason: str, round_index: int = 0,
               metrics: dict | None = None) -> None:
        self.rejected[candidate.id] = {
            "candidate": candidate.to_dict(),
            "reason": reason,
            "round": round_index,
            "metrics": metrics or {},
            "model_round": round_index,
        }
        self.events.append(ArchiveEvent(round_index, "rejected", candidate.id, candidate.cluster, reason, metrics or {}))

    def prune(self, component_id: str, reason: str, round_index: int = 0,
              metrics: dict | None = None) -> None:
        comp = self.accepted.pop(component_id, None)
        if comp is None:
            raise KeyError(component_id)
        comp.active = False
        self.pruned[component_id] = {
            "component": asdict(comp),
            "reason": reason,
            "round": round_index,
            "metrics": metrics or {},
        }
        self.events.append(ArchiveEvent(round_index, "pruned", component_id, comp.cluster, reason, metrics or {}))

    def retryable(self, cluster: str | None = None, model_round: int | None = None) -> list[ComponentCandidate]:
        out = []
        for item in self.rejected.values():
            if cluster is not None and item["candidate"].get("cluster") != cluster:
                continue
            if model_round is not None and item.get("model_round") == model_round:
                continue
            out.append(ComponentCandidate.from_dict(item["candidate"]))
        return out

    def to_dict(self) -> dict:
        return {
            "candidates": {k: v.to_dict() for k, v in self.candidates.items()},
            "accepted": {k: asdict(v) for k, v in self.accepted.items()},
            "rejected": self.rejected,
            "pruned": self.pruned,
            "events": [asdict(e) for e in self.events],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ComponentArchive":
        d = json.loads(Path(path).read_text())
        arc = cls()
        arc.candidates = {k: ComponentCandidate.from_dict(v) for k, v in d.get("candidates", {}).items()}
        from msh.harness import DeploymentHarness

        for k, v in d.get("accepted", {}).items():
            c = dict(v)
            c["trigger"] = Trigger(**c.get("trigger", {}))
            c["scope"] = Scope(**c.get("scope", {}))
            c["provenance"] = Provenance(**c.get("provenance", {}))
            if isinstance(c.get("acceptance"), dict):
                c["acceptance"] = Acceptance(**c["acceptance"])
            arc.accepted[k] = Component(**c)
        arc.rejected = d.get("rejected", {})
        arc.pruned = d.get("pruned", {})
        arc.events = [ArchiveEvent(**e) for e in d.get("events", [])]
        return arc


FORBIDDEN = [
    (re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"), "email"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "phone/long-number"),
    (re.compile(r"\b[a-f0-9]{6,}_\d+\b"), "task-id"),
    (re.compile(r"\$\s?\d"), "money-value"),
    (re.compile(r"\b(?:reference|gold|oracle|test_assert)\b", re.IGNORECASE), "privileged-term"),
]


def audit_component_text(text: str) -> tuple[bool, str]:
    """Deployment-information and leakage audit for a candidate component."""
    t = (text or "").strip()
    if len(t) < 10:
        return False, "too_short"
    if "```" in t:
        return False, "contains_code_block"
    for rx, reason in FORBIDDEN:
        if rx.search(t):
            return False, reason
    if re.search(r"\b\d{6,}\b", t):
        return False, "long-id"
    return True, ""


def _clean_help(text: str) -> str:
    t = re.sub(r"```.*?```", " ", text or "", flags=re.DOTALL)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:600]


def _kind_for(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("page", "pagination", "next page", "page_index", "limit")):
        return "observation_format"
    if any(k in low for k in ("401", "422", "error", "retry", "login", "authentic", "parameter", "api doc")):
        return "check_hook"
    return "prompt_rule"


class Externalizer:
    """Generate and decide externalized components from cluster evidence."""

    def __init__(self, n_min: int = 3, max_candidates: int = 3, synthesizer=None,
                 trigger_after: int = 1):
        self.n_min = n_min
        self.max_candidates = max_candidates
        self.synthesizer = synthesizer
        # Recurrence trigger: inject only from the n-th occurrence of the
        # signature inside one trajectory (see ``msh.triggers.recurrence_table``
        # and ``scripts/audit_trigger`` for how to pick n offline).
        self.trigger_after = max(int(trigger_after), 1)

    def propose(self, rec: ClusterRecord, round_index: int = 0) -> list[ComponentCandidate]:
        if rec.n_states < self.n_min:
            return []
        help_text = _clean_help(rec.representative_help())
        # L4-only clusters have no help text, but their failure signatures are
        # exactly what the teacher needs to design a deployable check.  Do not
        # discard the cluster before giving the synthesizer a chance; without a
        # synthesizer there is still no evidence to generalise from.
        if not help_text and self.synthesizer is None:
            return []
        patterns = rec.trigger_patterns()
        pattern = patterns[0] if patterns else ""
        kind = _kind_for(help_text)
        # Every externalized component is state-local.  A generic prompt rule
        # would be visible on every task (the H0+ failure mode), so map it to
        # an observation hook; if no trigger exists, the candidate is refused
        # below.
        if kind == "prompt_rule":
            kind = "check_hook"
        synth_reason = ""
        if self.synthesizer is not None:
            try:
                synth = self.synthesizer.propose(rec)
                if synth.get("text"):
                    help_text = _clean_help(str(synth["text"]))
                    kind = str(synth.get("kind") or kind)
                    pattern = str(synth.get("pattern") or pattern)
                    synth_reason = str(synth.get("rationale") or "")[:200]
            except Exception as e:
                synth_reason = f"synthesizer_failed:{e!r}"[:200]
        if not help_text:
            return []
        # A state-local component without a trigger signature would become a
        # global rule; refuse it rather than recreate the H0+ failure.  A
        # prompt_rule is only allowed when the caller supplied task features
        # through the cluster's trigger patterns; otherwise it is refused too.
        if not pattern:
            cand = ComponentCandidate(
                id=f"{rec.id}-needs-trigger",
                cluster=rec.id,
                kind=kind,
                text=help_text,
                trigger=Trigger(error_pattern="", after=self.trigger_after,
                                phase="after_observation", cluster=rec.id),
                provenance=self._provenance(rec, help_text, round_index),
                audit_ok=False,
                audit_reason="missing_trigger_signature",
                notes=("Cluster has help but no observation signature; collect a trigger before externalizing."
                       + (f" {synth_reason}" if synth_reason else "")),
            )
            return [cand]
        ok, reason = audit_component_text(help_text)
        phase = "after_observation" if pattern else "start"
        trigger = Trigger(
            error_pattern=pattern,
            # ``after`` > 1 makes the rule a *recurrence* trigger: the note is
            # injected from the n-th occurrence of the signature inside one
            # trajectory.  Half of all error events self-recover (ReInBench
            # 2610.36471), so a single occurrence is a weak signal; the offline
            # audit reports the smallest ``after`` that is specific enough.
            after=max(int(self.trigger_after), 1),
            phase=phase,
            cluster=rec.id,
            max_fires=3,
        )
        prov = self._provenance(rec, help_text, round_index)
        cand = ComponentCandidate(
            id=self._component_id(rec.id, kind, round_index),
            cluster=rec.id,
            kind=kind,
            text=help_text,
            trigger=trigger,
            provenance=prov,
            audit_ok=ok,
            audit_reason=reason,
            notes=synth_reason,
        )
        return [cand][: self.max_candidates]

    @staticmethod
    def _component_id(cluster: str, kind: str, round_index: int | None = None) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", cluster).strip("-").lower() or "cluster"
        # The round is part of the id: without it a cluster proposed again in a
        # later round collides with the existing component and
        # ``DeploymentHarness.add`` raises, killing the whole round.
        return f"ext-{slug}-{kind}" + (f"-r{round_index}" if round_index is not None else "")

    @staticmethod
    def _provenance(rec: ClusterRecord, help_text: str, round_index: int) -> Provenance:
        return Provenance(
            source_states=[e.task_id for e in rec.repaired],
            help_samples=[e.help_text for e in rec.repaired if e.help_text][:5],
            n_states=rec.n_states,
            rep=round(rec.rep, 4),
            kappa_bar=None if rec.kappa_bar is None else round(rec.kappa_bar, 6),
            deployable=rec.deployable_d1(),
            proposal_round=round_index,
        )

    @staticmethod
    def decide(candidate: ComponentCandidate, comparison: EvalComparison,
               min_gain: float = 0.0, max_regression: int = 0,
               max_cost: float | None = None,
               harm_tolerance: float | None = None,
               gate_mode: str = "benefit",
               min_gain_ci: float | None = None) -> tuple[bool, str]:
        """Acceptance rule: audit clean, no large regression, gain criterion.

        ``gate_mode``:

        * ``benefit`` -- the component must show a positive **point estimate**
          on the evaluation set (the CI is reported, not gated on);
        * ``safety`` -- the component must not show a materially negative point
          estimate (``harm_tolerance``); its benefit is judged by the mechanism
          gate on the states it targets.

        Why the CI is not the gate: with 84 tasks and k=4 repeats the paired
        bootstrap resolves only about +-7.5pp (simulated: a no-op component has
        SD 3.8pp on the mean difference), so a CI-lower-bound test at -2pp
        rejects a component whose *true* effect is +3pp (expected lower bound
        -4.6pp) and only a true effect above ~+5pp would pass.  That is not a
        safety check, it is a much stricter benefit test in disguise, and it
        rejects every real component.  The regression count, which is computed
        with a magnitude threshold (``min_regression_delta``), is the part of
        the comparison that actually has power.
        """
        if gate_mode not in ("benefit", "safety"):
            raise ValueError(f"gate_mode must be benefit|safety, got {gate_mode!r}")
        if not candidate.audit_ok:
            return False, f"audit: {candidate.audit_reason}"
        if len(comparison.regressions) > max_regression:
            return False, "regression"
        if gate_mode == "safety":
            tol = abs(harm_tolerance) if harm_tolerance is not None else 0.0
            if comparison.gain < -tol:
                return False, "harm"
        elif comparison.gain <= min_gain:
            return False, "gain_not_positive"
        elif min_gain_ci is not None and comparison.ci:
            # Optional stricter form: the CI lower bound must clear a threshold.
            # Only use it on a task set large enough to resolve it -- at 84 tasks
            # with k=4 the bootstrap resolves about +-7.5pp, so a CI-lower-bound
            # test at 0 rejects components whose true effect is +3pp.
            if comparison.ci[0] <= min_gain_ci:
                return False, "gain_ci_not_positive"
        if max_cost is not None:
            spent = sum(float(v) for v in comparison.cost.values() if isinstance(v, (int, float)))
            if spent > max_cost:
                return False, "cost"
        return True, "accepted"

    @staticmethod
    def should_prune(delta_ci: list[float] | None, retention: float | None,
                     retention_threshold: float = 0.8,
                     delta_prune: float = 0.0) -> tuple[bool, str]:
        """Prune only when the ablated harness is not worse and behaviour is retained."""
        if retention is None:
            return False, "no_retention_measurement"
        if retention < retention_threshold:
            return False, "retention_below_threshold"
        if delta_ci is None:
            return False, "no_prune_ci"
        if delta_ci[0] < -abs(delta_prune):
            return False, "prune_hurts_j"
        return True, "pruned"


SYNTH_PROMPT = """You are designing ONE deployment-time harness component from a cluster of validated failure repairs.

Cluster category: {category}
Number of repaired states: {n_states}
Mean per-token kappa: {kappa_bar}
Representative minimal help texts:
{helps}

Failure observation signatures:
{signatures}

Design a component that is:
- generic to this cluster, not tied to one task or one literal value;
- state-local: provide a regex trigger that matches a distinctive substring of the failure observation, or explain why a start-of-task rule is unavoidable;
- trigger-specific: the pattern MUST NOT be a generic token such as "Output", "error", "Traceback", "Execution successful", or a common API name. It must fire on the failure signature and must NOT fire on observations from already-successful trajectories. If no such pattern exists, return an empty pattern;
- safe: no code blocks, no reference-solution values, no emails/phone numbers/ids/amounts, no test assertions;
- minimal: at most two sentences.

Reply with JSON only:
{{"kind": "prompt_rule|check_hook|observation_format|structural", "text": "<component text>", "pattern": "<regex or empty>", "rationale": "<one sentence>"}}
"""


class TeacherComponentSynthesizer:
    """Use the teacher to turn cluster evidence into one generic component.

    This is not a global prompt search: the teacher sees only the cluster's
    validated repairs and must return a trigger + a generic rule.  The result
    still goes through the same leakage/deployability audit and dev_sel
    acceptance as any other candidate.
    """

    def __init__(self, teacher, max_tokens: int = 4000):
        self.teacher = teacher
        self.max_tokens = max_tokens

    def propose(self, rec: ClusterRecord) -> dict:
        import json as _json
        import re as _re

        helps = "\n".join(f"- {h}" for h in rec.helps[:8]) or "(none)"
        sigs = "\n".join(f"- {s}" for s in [e.failure_signature for e in rec.evidence if e.failure_signature][:8]) or "(none)"
        prompt = SYNTH_PROMPT.format(
            category=rec.category,
            n_states=rec.n_states,
            kappa_bar="unknown" if rec.kappa_bar is None else f"{rec.kappa_bar:.4f}",
            helps=helps,
            signatures=sigs,
        )
        r = self.teacher.chat([{"role": "user", "content": prompt}], tag="component_synth",
                              max_tokens=self.max_tokens)
        m = _re.search(r"\{.*\}", r.content, flags=_re.DOTALL)
        if not m:
            raise ValueError("component synthesizer returned no JSON")
        d = _json.loads(m.group(0))
        kind = str(d.get("kind", "")).strip()
        if kind not in ("prompt_rule", "check_hook", "observation_format", "structural"):
            raise ValueError(f"invalid component kind: {kind}")
        return {"kind": kind, "text": str(d.get("text", "")).strip(),
                "pattern": str(d.get("pattern", "")).strip(),
                "rationale": str(d.get("rationale", "")).strip()}
