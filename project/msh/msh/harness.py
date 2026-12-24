"""Deployment harness components (v0.3.1 §5.4, §6.4).

This is the storage/selection layer for the deployment harness H. It starts
with text components because they are enough for the first MSH experiments:

* ``prompt_rule``: a general rule injected before the task (e.g. "list APIs
  have pages");
* ``check_hook``: a pre-action reminder (kept as text for now; hard blocking
  is deliberately not implemented — HAD shows hard masks can hurt);
* ``observation_format``: a note about how to read long outputs;
* ``structural``: state tracking / planning components that come from
  harness search rather than from single-step help.

The actual application to the agent is a single ``prompt_suffix`` string. This
keeps the first implementation auditable and reversible; action-level hooks can
be added later without changing the component records.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field


@dataclass
class Trigger:
    """When a deployment component is allowed to act.

    The default is a global start-of-task rule, which keeps the old H0+
    components backward compatible.  New externalized components should set
    ``error_pattern``/``phase``/``cluster`` so they only fire in the relevant
    state; a component with a pattern is deliberately excluded from the
    initial prompt by :meth:`DeploymentHarness.prompt_suffix`.
    """

    error_pattern: str = ""
    after: int = 1
    phase: str = "start"  # start | before_action | after_observation | before_submit
    task_features: dict = field(default_factory=dict)
    cluster: str = ""
    max_fires: int = 0  # 0 = unlimited

    def is_global(self) -> bool:
        return not self.error_pattern and self.phase == "start" and not self.task_features and not self.cluster

    def matches_task(self, task_id: str | None, instruction: str = "") -> bool:
        for key, value in (self.task_features or {}).items():
            hay = f"{task_id or ''} {instruction}".lower()
            vals = value if isinstance(value, (list, tuple, set)) else [value]
            if not any(str(v).lower() in hay for v in vals):
                return False
        return True


@dataclass
class Scope:
    task_ids: list[str] = field(default_factory=list)
    scenario_prefixes: list[str] = field(default_factory=list)
    split: str = ""

    def matches(self, task_id: str | None) -> bool:
        if not task_id:
            return not (self.task_ids or self.scenario_prefixes)
        if self.task_ids and task_id not in self.task_ids:
            return False
        if self.scenario_prefixes and not any(task_id.startswith(p) for p in self.scenario_prefixes):
            return False
        return True


@dataclass
class Provenance:
    """Why this component exists; required for externalized candidates."""

    source_states: list[str] = field(default_factory=list)
    help_samples: list[str] = field(default_factory=list)
    n_states: int = 0
    rep: float | None = None
    kappa_bar: float | None = None
    deployable: bool | None = None
    ext_gain: float | None = None
    ext_gain_ci: list[float] | None = None
    proposal_round: int = 0
    notes: str = ""


@dataclass
class Acceptance:
    accepted: bool = False
    gain: float | None = None
    gain_ci: list[float] | None = None
    regressions: list[str] = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    reason: str = ""
    round: int = 0


@dataclass
class Component:
    id: str
    kind: str  # prompt_rule | check_hook | observation_format | structural
    text: str
    cluster: str = ""
    source: str = ""  # "msh_externalized" | "harness_search"
    active: bool = True
    added_round: int = 0
    meta: dict = field(default_factory=dict)
    trigger: Trigger = field(default_factory=Trigger)
    scope: Scope = field(default_factory=Scope)
    provenance: Provenance = field(default_factory=Provenance)
    acceptance: Acceptance | None = None
    retention: float | None = None

    def __post_init__(self):
        allowed = {"prompt_rule", "check_hook", "observation_format", "structural"}
        if self.kind not in allowed:
            raise ValueError(f"unknown component kind: {self.kind}")

    def applies(self, task_id: str | None, phase: str = "start") -> bool:
        if not self.active:
            return False
        if not self.scope.matches(task_id):
            return False
        if self.trigger.phase and self.trigger.phase != phase:
            # a pattern hook is applied after observations, not at task start
            if not (self.trigger.phase == "after_observation" and phase == "observation"):
                return False
        return self.trigger.matches_task(task_id)

    def effective_pattern(self) -> str:
        return self.trigger.error_pattern or str(self.meta.get("pattern", ""))


@dataclass
class DeploymentHarness:
    harness_id: str = "H0"
    components: list[Component] = field(default_factory=list)
    # A whole instruction template replacing the default agent prompt.  This is
    # what harness self-evolution actually mutates: a component library of
    # two-sentence notes has far too little capacity to change behaviour (E18:
    # a note moved nothing, and the block+info variant fixed the immediate step
    # but not the task).  ``None`` keeps the stock AppWorld template.
    prompt_template: str | None = None
    # Which failure clusters a template revision was written for.  Pruning then
    # means ablating a revision's contribution, not removing a component.
    provenance: list[str] = field(default_factory=list)

    def active(self) -> list[Component]:
        return [c for c in self.components if c.active]

    def prompt_suffix(self, task_id: str | None = None, instruction: str = "") -> str:
        """Text appended to the initial user message for the agent.

        Only components whose trigger is global/start-of-task are inlined.
        State-local components are applied through :class:`RecoveryHook`.
        """
        rules = []
        for c in self.active():
            if not c.applies(task_id, phase="start"):
                continue
            if c.effective_pattern():
                continue
            if c.trigger.task_features and not c.trigger.matches_task(task_id, instruction):
                continue
            rules.append(c.text.strip())
        return "\n".join(f"- {r}" for r in rules if r)

    def get(self, component_id: str) -> Component | None:
        return next((c for c in self.components if c.id == component_id), None)

    def add(self, component: Component) -> None:
        if self.get(component.id) is not None:
            raise ValueError(f"duplicate component id: {component.id}")
        self.components.append(component)

    def prune(self, component_id: str) -> bool:
        """Mark a component inactive (reversible; it stays in the archive)."""
        c = self.get(component_id)
        if c is None:
            return False
        c.active = False
        return True

    def without(self, component_id: str) -> "DeploymentHarness":
        """Copy with one component removed (used for ablation / retention tests)."""
        return DeploymentHarness(
            harness_id=f"{self.harness_id}_minus_{component_id}",
            components=[Component(**{**asdict(c), "active": c.active and c.id != component_id})
                        for c in self.components],
        )

    def to_dict(self) -> dict:
        return {"harness_id": self.harness_id, "components": [asdict(c) for c in self.components],
                "prompt_template": self.prompt_template, "provenance": list(self.provenance)}

    @classmethod
    def from_dict(cls, d: dict) -> "DeploymentHarness":
        comps = []
        for c in d.get("components", []):
            c = dict(c)
            if isinstance(c.get("trigger"), dict):
                c["trigger"] = Trigger(**c["trigger"])
            if isinstance(c.get("scope"), dict):
                c["scope"] = Scope(**c["scope"])
            if isinstance(c.get("provenance"), dict):
                c["provenance"] = Provenance(**c["provenance"])
            if isinstance(c.get("acceptance"), dict):
                c["acceptance"] = Acceptance(**c["acceptance"])
            comps.append(Component(**c))
        return cls(harness_id=d.get("harness_id", "H0"), components=comps,
                   prompt_template=d.get("prompt_template"),
                   provenance=list(d.get("provenance") or []))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "DeploymentHarness":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def before_action_spec(self, task_id: str | None = None,
                           instruction: str = "") -> list[dict]:
        """Rules for the pre-execution validator (mechanism-level components).

        A before-action component does not append advice to an observation; it
        *blocks* an action that violates a precondition and returns a synthetic
        observation instead.  That is the difference between a note (which E18
        showed can cost 22.5pp on already-solved tasks) and a mechanism, and it
        is the only form that can address ``premature_completion``, whose
        trigger is "the agent is about to stop", not "an error appeared".
        """
        out = []
        for c in self.active():
            check = c.meta.get("before_action") or {}
            if not check:
                continue
            if task_id is not None and not c.scope.matches(task_id):
                continue
            if c.trigger.task_features and not c.trigger.matches_task(task_id, instruction):
                continue
            out.append({
                "id": c.id,
                "block_pattern": str(check.get("block_pattern") or ""),
                "require_present": str(check.get("require_present") or ""),
                "require_absent": str(check.get("require_absent") or ""),
                "note": c.text,
                "max_fires": int(c.trigger.max_fires or c.meta.get("max_fires", 0)),
            })
        return out

    def hook_spec(self, task_id: str | None = None, instruction: str = "") -> list[dict]:
        """Rules for the dynamic recovery hook (state-local components)."""
        out = []
        for c in self.active():
            pattern = c.effective_pattern()
            if not pattern:
                continue
            if task_id is not None and not c.scope.matches(task_id):
                continue
            # task_features triggers need the instruction; without it a
            # state-local component silently never fires.
            if c.trigger.task_features and not c.trigger.matches_task(task_id, instruction):
                continue
            out.append({
                "id": c.id,
                "pattern": pattern,
                "note": c.text,
                "after": int(c.trigger.after or c.meta.get("after", 1)),
                # 0 = unlimited.  Dropping this field made every component fire
                # without bound inside a single episode.
                "max_fires": int(c.trigger.max_fires or c.meta.get("max_fires", 0)),
            })
        return out


@dataclass
class BeforeActionRule:
    """Declarative precondition on the action the student is about to execute.

    The rule blocks when ``block_pattern`` matches the proposed code **and**
    the precondition fails: ``require_present`` must be found somewhere in what
    the student has already seen, ``require_absent`` must not be.  Everything
    is a regex over deployment-visible text (the proposed code and the
    observations so far), so the component satisfies the deployability
    criterion -- no reference solution, no test data, no privileged state.
    """
    id: str
    block_pattern: str
    note: str
    require_present: str = ""
    require_absent: str = ""
    max_fires: int = 0


class BeforeActionHook:
    """Pre-execution validator: block an action that violates a precondition.

    Returns ``None`` to allow the action, or a synthetic observation that is
    put in place of the real environment output.  The blocked step still costs
    a step, which is deliberate: a blocked action must not be free, otherwise
    the student can retry forever.
    """

    def __init__(self, spec: list[dict] | None = None):
        self.rules = [BeforeActionRule(**r) for r in (spec or [])]
        self.counts: dict[str, int] = {}
        self.fired: dict[str, int] = {}

    def __call__(self, code: str, history: str = "") -> str | None:
        if not self.rules or not code:
            return None
        notes = []
        for r in self.rules:
            if not r.block_pattern or not re.search(r.block_pattern, code, flags=re.IGNORECASE):
                continue
            self.counts[r.id] = self.counts.get(r.id, 0) + 1
            if r.require_present and not re.search(r.require_present, history, flags=re.IGNORECASE):
                blocked = True
            elif r.require_absent and re.search(r.require_absent, history, flags=re.IGNORECASE):
                blocked = True
            else:
                blocked = False
            if not blocked:
                continue
            if r.max_fires and self.fired.get(r.id, 0) >= r.max_fires:
                continue
            self.fired[r.id] = self.fired.get(r.id, 0) + 1
            notes.append(f"- {r.note}")
        if not notes:
            return None
        return ("[Harness check] This action was not executed because it violates a "
                "precondition:\n" + "\n".join(notes) +
                "\nReconsider what still has to be done before this action.")

    def stats(self) -> dict:
        return {"counts": dict(self.counts), "fired": dict(self.fired)}


@dataclass
class RecoveryRule:
    id: str
    pattern: str
    note: str
    after: int = 1
    max_fires: int = 0


class RecoveryHook:
    """Append a recovery note to the observation *after* a matching error.

    This is the deployment-time middleware form of an externalized component:
    it only acts when the failure signature appears, so it does not distract
    the model on tasks that never hit that error.
    """

    def __init__(self, spec: list[dict] | None = None):
        self.rules = [RecoveryRule(**r) for r in (spec or [])]
        self.counts: dict[str, int] = {}
        self.fired: dict[str, int] = {}

    def __call__(self, output: str) -> str:
        if not self.rules:
            return output
        notes = []
        for r in self.rules:
            if re.search(r.pattern, output, flags=re.IGNORECASE):
                self.counts[r.id] = self.counts.get(r.id, 0) + 1
                if self.counts[r.id] < r.after:
                    continue
                if r.max_fires and self.fired.get(r.id, 0) >= r.max_fires:
                    continue
                self.fired[r.id] = self.fired.get(r.id, 0) + 1
                notes.append(f"- {r.note}")
        if not notes:
            return output
        return output.rstrip() + "\n\n[Recovery note]\n" + "\n".join(notes) + "\n"
