"""GEPA-style evolution of the teaching harness (v0.3.1 §6.5).

Only the prompt templates and K are evolvable; the executor, verifier,
leakage audit and kappa scorer stay fixed.  A proposal changes one template;
the old/new versions are evaluated on the same dev_val failure set and the
new version is accepted only when ``Cov - lambda * kappa_bar`` improves with a
paired bootstrap lower bound > 0 and Leak == 0.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from msh.search import paired_bootstrap_ci
from msh.teaching import TeachingVersion


@dataclass
class TeachingEval:
    n_states: int
    coverage: float
    kappa_bar: float | None
    leak: int = 0
    per_state_scores: list[float] = field(default_factory=list)
    per_state_covered: list[int] = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    notes: str = ""
    # appended for pairing checks; old positional construction still works
    state_ids: list[str] = field(default_factory=list)
    per_state_kappa: list[float | None] = field(default_factory=list)

    def objective(self, lam: float = 0.5) -> float:
        kb = 0.0 if self.kappa_bar is None else self.kappa_bar
        return self.coverage - lam * kb


@dataclass
class TeachingDiagnostics:
    unfixed: list[dict] = field(default_factory=list)
    high_kappa: list[dict] = field(default_factory=list)
    leaked: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TeachingProposal:
    version: TeachingVersion
    changed: str
    reason: str


@dataclass
class TeachingEvent:
    round: int
    version: int
    changed: str
    accepted: bool
    reason: str
    old_objective: float
    new_objective: float
    ci: list[float]


class TeachingArchive:
    def __init__(self):
        self.accepted: list[TeachingVersion] = []
        self.rejected: list[dict] = []
        self.events: list[TeachingEvent] = []

    def add_accepted(self, version: TeachingVersion) -> None:
        self.accepted.append(version)

    def add_rejected(self, version: TeachingVersion, reason: str, metrics: dict | None = None) -> None:
        self.rejected.append({"version": version.to_dict(), "reason": reason, "metrics": metrics or {}})

    def to_dict(self) -> dict:
        return {
            "accepted": [v.to_dict() for v in self.accepted],
            "rejected": self.rejected,
            "events": [asdict(e) for e in self.events],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "TeachingArchive":
        d = json.loads(Path(path).read_text())
        arc = cls()
        arc.accepted = [TeachingVersion(**v) for v in d.get("accepted", [])]
        arc.rejected = d.get("rejected", [])
        arc.events = [TeachingEvent(**e) for e in d.get("events", [])]
        return arc


class TeachingEvolution:
    """Evaluate and accept one teaching-harness edit at a time."""

    def __init__(self, lam: float = 0.5, kappa_max: float | None = None,
                 min_gain: float = 0.0, seed: int = 20261214,
                 min_states: int = 0, groups: list[str] | None = None):
        self.lam = lam
        self.kappa_max = kappa_max
        self.min_gain = min_gain
        self.min_states = min_states
        self.groups = groups
        self.rng = random.Random(seed)

    def accept(self, old: TeachingEval, new: TeachingEval, seed: int | None = None) -> tuple[bool, list[float], str]:
        if new.leak > 0:
            return False, [0.0, 0.0], "leak"
        if new.n_states != old.n_states:
            return False, [0.0, 0.0], "different_state_set"
        if len(new.per_state_scores) != len(old.per_state_scores) or not new.per_state_scores:
            return False, [0.0, 0.0], "missing_paired_scores"
        if old.state_ids and new.state_ids and old.state_ids != new.state_ids:
            # Pairing by position is only valid when both versions saw the same
            # states in the same order.
            return False, [0.0, 0.0], "state_id_mismatch"
        if self.min_states and old.n_states < self.min_states:
            # Report "not enough evidence" instead of "the proposal is bad":
            # a percentile bootstrap on a handful of states can essentially
            # never produce a strictly positive lower bound.
            return False, [0.0, 0.0], f"insufficient_states({old.n_states}<{self.min_states})"
        groups = self.groups
        if groups is not None and len(groups) != len(new.per_state_scores):
            groups = None
        _, ci = paired_bootstrap_ci(new.per_state_scores, old.per_state_scores,
                                    seed=self.rng.randrange(1 << 30) if seed is None else seed,
                                    groups=groups)
        if ci[0] <= self.min_gain:
            return False, ci, "objective_ci_not_positive"
        return True, ci, "accepted"

    def kappa_on_common(self, old: TeachingEval, new: TeachingEval) -> dict:
        """Compare kappa_bar only on states both versions covered.

        Comparing each version's kappa over its own covered subset rewards a
        version that merely dropped the hard states; §6.5 requires the common
        subset.
        """
        if not old.per_state_kappa or not new.per_state_kappa:
            return {"n_common": 0, "old": None, "new": None}
        pairs = [(a, b) for a, b, ca, cb in zip(old.per_state_kappa, new.per_state_kappa,
                                                old.per_state_covered or [1] * len(old.per_state_kappa),
                                                new.per_state_covered or [1] * len(new.per_state_kappa))
                 if ca and cb and a is not None and b is not None]
        if not pairs:
            return {"n_common": 0, "old": None, "new": None}
        return {"n_common": len(pairs),
                "old": sum(a for a, _ in pairs) / len(pairs),
                "new": sum(b for _, b in pairs) / len(pairs)}

    def step(self, old_version: TeachingVersion, old_eval: TeachingEval,
             diagnose_fn, propose_fn, evaluate_fn, round_index: int = 0,
             max_proposals: int = 3, archive: TeachingArchive | None = None):
        """Run up to ``max_proposals`` one-edit proposals.

        ``diagnose_fn(old_version)`` returns TeachingDiagnostics;
        ``propose_fn(old_version, diagnostics)`` returns TeachingProposal;
        ``evaluate_fn(version)`` returns TeachingEval on the same S_val.
        """
        archive = archive or TeachingArchive()
        current_version, current_eval = old_version, old_eval
        history = []
        for _ in range(max_proposals):
            diag = diagnose_fn(current_version)
            prop = propose_fn(current_version, diag)
            new_eval = evaluate_fn(prop.version)
            ok, ci, reason = self.accept(current_eval, new_eval)
            event = TeachingEvent(
                round=round_index,
                version=prop.version.version,
                changed=prop.changed,
                accepted=ok,
                reason=reason,
                old_objective=current_eval.objective(self.lam),
                new_objective=new_eval.objective(self.lam),
                ci=ci,
            )
            archive.events.append(event)
            history.append(asdict(event))
            if ok:
                archive.add_accepted(prop.version)
                current_version, current_eval = prop.version, new_eval
            else:
                archive.add_rejected(prop.version, reason,
                                     {"objective": new_eval.objective(self.lam), "ci": ci})
        return current_version, current_eval, history, archive


def diagnostics_from_repairs(repairs: list[dict], kappa_max: float | None = None) -> TeachingDiagnostics:
    """Build the §6.5 diagnostic buckets from repair JSON records."""
    diag = TeachingDiagnostics()
    for r in repairs:
        tid = str(r.get("task_id", "?"))
        if r.get("status") != "repaired":
            diag.unfixed.append({"task_id": tid, "status": r.get("status"), "category": r.get("category"),
                                 "error": r.get("error", "")[:300]})
            continue
        lr = next((x for x in r.get("levels", []) if x.get("level") == r.get("chosen_level")), None)
        k = None
        if lr and lr.get("kappa"):
            kk = lr["kappa"]
            k = kk.get("kappa_per_token")
            if k is None:
                k = float(kk.get("kappa", 0.0)) / max(float(kk.get("mean_tokens", 1.0)), 1.0)
        if kappa_max is not None and k is not None and k > kappa_max:
            diag.high_kappa.append({"task_id": tid, "category": r.get("category"), "level": r.get("chosen_level"),
                                    "kappa_per_token": k})
        for x in r.get("levels", []):
            if x.get("audit_ok") is False:
                diag.leaked.append({"task_id": tid, "level": x.get("level"), "help_text": (x.get("help_text") or "")[:300]})
    return diag


PROPOSER_PROMPT = """You are improving a teaching harness for an AI agent that solves tasks through Python APIs.

The harness has four editable templates:
- locator_prompt: finds the earliest decisive error step and proposes a replacement action.
- l1_text: a static "this exact action failed" notice.
- l2_prompt: a one/two-sentence constraint hint; must not name APIs, code, or concrete values.
- l3_prompt: a one-to-three-sentence mechanism hint; may use the reference solution but must not leak concrete values.

Current templates:
--- locator_prompt ---
{locator_prompt}
--- l1_text ---
{l1_text}
--- l2_prompt ---
{l2_prompt}
--- l3_prompt ---
{l3_prompt}

Diagnostics from the same dev_val failure set:
- unfixed: {unfixed}
- high_kappa: {high_kappa}
- leaked: {leaked}

Propose EXACTLY ONE edit that should improve coverage or lower kappa without leaking. Do not rewrite multiple templates. Reply with JSON only:
{{"changed": "locator_prompt|l1_text|l2_prompt|l3_prompt", "new_text": "<the full new template>", "reason": "<one sentence>"}}
"""


class TeacherProposer:
    """Teacher-as-proposer for teaching-harness edits (GEPA-style reflection)."""

    def __init__(self, teacher, max_tokens: int = 12000):
        self.teacher = teacher
        self.max_tokens = max_tokens

    def propose(self, version: TeachingVersion, diagnostics: TeachingDiagnostics) -> TeachingProposal:
        import json as _json
        import re as _re

        prompt = PROPOSER_PROMPT.format(
            locator_prompt=version.locator_prompt,
            l1_text=version.l1_text,
            l2_prompt=version.l2_prompt,
            l3_prompt=version.l3_prompt,
            unfixed=_json.dumps(diagnostics.unfixed[:8], ensure_ascii=False),
            high_kappa=_json.dumps(diagnostics.high_kappa[:8], ensure_ascii=False),
            leaked=_json.dumps(diagnostics.leaked[:8], ensure_ascii=False),
        )
        r = self.teacher.chat([{"role": "user", "content": prompt}], tag="teaching_proposer",
                              max_tokens=self.max_tokens)
        m = _re.search(r"\{.*\}", r.content, flags=_re.DOTALL)
        if not m:
            raise ValueError("teaching proposer returned no JSON")
        data = _json.loads(m.group(0))
        changed = str(data.get("changed", ""))
        if changed not in ("locator_prompt", "l1_text", "l2_prompt", "l3_prompt"):
            raise ValueError(f"invalid changed field: {changed}")
        new_text = str(data.get("new_text", "")).strip()
        if not new_text:
            raise ValueError("empty new_text")
        values = version.to_dict()
        values["version"] = version.version + 1
        values[changed] = new_text
        return TeachingProposal(version=TeachingVersion(**values), changed=changed,
                                reason=str(data.get("reason", ""))[:300])
