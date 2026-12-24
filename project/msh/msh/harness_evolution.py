"""Harness self-evolution: evolve the agent's instruction template.

Why this module exists
----------------------
MSH's externalisation was built as a *component library*: one two-sentence note
per failure cluster, accepted or rejected by four per-component gates.  That has
too little capacity to change behaviour.  A note moved the failing action's NLL
by zero on 4 of 7 states; the strongest variant (block + ``api_docs`` + credential
pointer) cut the immediate step's error rate 4x and still left task success at
~1%.  Classic harness self-evolution work mutates the whole prompt or workflow
over many iterations with a population and Pareto selection, and reports large
gains.  This module implements that loop.

Two properties are kept because MSH needs them:

* **coarse-grained provenance** -- every revision records which failure clusters
  motivated it, so pruning can ablate a revision's contribution instead of
  removing an isolated component.  That is what makes "the harness shrinks as
  the model improves" possible without giving up whole-prompt capacity.
* **a fixed acceptance rule** -- Pareto dominance over per-instance scores plus a
  floor on the protected set.  Our own history is the reason: changing the gate
  every round made consecutive results incomparable, and an aggregate score hid
  a -22.5pp regression on tasks the student already solved.

The selection logic is pure and CPU-testable; the teacher and the rollouts are
injected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

# The stock AppWorld template is a Jinja template with these three placeholders.
# A revised template must keep them or ``initial_messages`` fails to render.
PLACEHOLDERS = ("instruction", "main_user", "app_descriptions")


@dataclass
class HarnessCandidate:
    """One candidate instruction template plus its per-instance validation scores."""

    id: str
    prompt_text: str
    parent_id: str | None = None
    # failure clusters (or task ids) this revision was written for
    provenance: list[str] = field(default_factory=list)
    # task_id -> success rate on the validation set; None until evaluated
    scores: dict[str, float] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def mean(self) -> float | None:
        if not self.scores:
            return None
        return sum(self.scores.values()) / len(self.scores)

    def to_dict(self) -> dict:
        return {"id": self.id, "prompt_text": self.prompt_text, "parent_id": self.parent_id,
                "provenance": list(self.provenance), "scores": self.scores, "meta": self.meta}


# ------------------------------------------------------------------ selection
def dominates(a: dict[str, float], b: dict[str, float], ids: list[str],
              eps: float = 1e-9) -> bool:
    """True when ``a`` is at least as good as ``b`` everywhere and better somewhere.

    Per-instance dominance is what keeps a large gain on a few tasks from hiding
    a loss on many: an aggregate mean would accept the trade.
    """
    better = False
    for t in ids:
        if t not in a or t not in b:
            continue
        if a[t] < b[t] - eps:
            return False
        if a[t] > b[t] + eps:
            better = True
    return better


def pareto_front(pool: list[HarnessCandidate], ids: list[str]) -> list[HarnessCandidate]:
    """Non-dominated candidates over the given instances."""
    scored = [c for c in pool if c.scores]
    front = []
    for c in scored:
        if not any(dominates(o.scores, c.scores, ids) for o in scored if o is not c):
            front.append(c)
    return front


def protected_floor_ok(cand: HarnessCandidate, parent: HarnessCandidate,
                       protected_ids: list[str], tolerance: float) -> tuple[bool, str]:
    """Reject a candidate that loses more than ``tolerance`` on protected tasks.

    ``protected_ids`` are tasks the parent already solves.  The aggregate mean is
    blind to them: E18's component was +1.49pp on dev and +2.27pp on its source
    states while costing -22.5pp on already-solved tasks.
    """
    if not cand.scores or not parent.scores:
        return False, "unevaluated"
    drops = {t: parent.scores[t] - cand.scores[t]
             for t in protected_ids
             if t in cand.scores and t in parent.scores and cand.scores[t] < parent.scores[t]}
    if not drops:
        return True, "no_protected_drop"
    worst = max(drops.values())
    if worst > tolerance:
        return False, f"protected_drop:{worst:.3f}@{max(drops, key=drops.get)}"
    return True, f"protected_drop_within_tolerance:{worst:.3f}"


def placeholders_present(prompt_text: str) -> bool:
    """A revised template must still render the AppWorld agent prompt."""
    return all(f"{p}" in prompt_text for p in PLACEHOLDERS)


# ------------------------------------------------------------------- proposer
REFLECT_PROMPT = """You are improving the system instructions of an AI agent that solves tasks by calling Python APIs.

Current instructions (a Jinja template; it MUST keep the three placeholders
{placeholders} exactly as written):

```jinja
{prompt}
```

The agent failed these tasks. Full traces (its own code and what the environment returned):

{traces}

Cluster labels of the failures: {clusters}

Write a **complete revised instruction template**. Guidelines:
- Keep the three Jinja placeholders unchanged; keep the overall structure and
  the action format (a short thought followed by exactly one ```python block).
- Change what the agent should *do*, not how it is told: prefer concrete
  procedures (what to look up first, what to verify before finishing, how to
  recover from an error) over exhortations.
- Do not mention any task id, name, email, phone number, amount or other
  concrete value from the traces; instructions must stay task-agnostic.
- Do not add a rule that only helps one of the traces above.

Return JSON only:
{{"rationale": "<one or two sentences on what changed and why>", "prompt": "<the full revised template>"}}"""


def parse_proposal(text: str) -> tuple[str, str]:
    """Return ``(rationale, prompt)`` from a teacher reply."""
    raw = text.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in teacher reply")
    data = json.loads(raw[start:end + 1])
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("proposal has no prompt")
    return str(data.get("rationale") or ""), prompt


def _trace_text(traj, max_chars: int = 900) -> str:
    lines = []
    for s in traj.steps:
        out = s.output if len(s.output) <= max_chars else s.output[:max_chars] + "...[truncated]"
        lines.append(f"### Step {s.index}\n```python\n{s.code}\n```\nOutput:\n```\n{out}\n```")
    return "\n\n".join(lines)


# ------------------------------------------------------------------- evolution
class HarnessEvolution:
    """GEPA-style loop: reflect on full traces, propose a whole template, evaluate.

    ``evaluate_fn(candidate)`` must return ``{task_id: success_rate}`` on the
    validation set; ``propose_fn(prompt, traces, clusters)`` must return the raw
    teacher reply.  Both are injected so the loop is testable without a GPU.
    """

    def __init__(self, propose_fn, evaluate_fn, val_ids: list[str],
                 protected_ids: list[str] | None = None,
                 protected_tolerance: float = 0.0,
                 pool: list[HarnessCandidate] | None = None):
        self.propose_fn = propose_fn
        self.evaluate_fn = evaluate_fn
        self.val_ids = list(val_ids)
        self.protected_ids = list(protected_ids or [])
        self.protected_tolerance = protected_tolerance
        self.pool: list[HarnessCandidate] = list(pool or [])
        self.rejected: list[dict] = []
        self._n = len(self.pool)

    def evaluate(self, cand: HarnessCandidate) -> HarnessCandidate:
        cand.scores = self.evaluate_fn(cand)
        return cand

    def propose(self, parent: HarnessCandidate, traces: list, clusters: list[str],
                n_traces: int = 8) -> HarnessCandidate | None:
        """One reflection step: full traces in, a revised template out."""
        picked = traces[:n_traces]
        reply = self.propose_fn(parent.prompt_text, picked, clusters)
        try:
            rationale, prompt = parse_proposal(reply)
        except Exception as e:
            self.rejected.append({"parent": parent.id, "reason": f"parse: {e!r}"[:200]})
            return None
        if not placeholders_present(prompt):
            self.rejected.append({"parent": parent.id, "reason": "missing_placeholders"})
            return None
        self._n += 1
        return HarnessCandidate(
            id=f"h{self._n}",
            prompt_text=prompt, parent_id=parent.id,
            provenance=list(clusters), meta={"rationale": rationale})

    def accept(self, cand: HarnessCandidate, parent: HarnessCandidate) -> tuple[bool, str]:
        """Fixed acceptance rule: protected floor, then Pareto non-dominance.

        The rule is deliberately not tunable per round.  Our earlier per-component
        gates were revised three times and every revision invalidated the previous
        round's numbers.
        """
        ok, why = protected_floor_ok(cand, parent, self.protected_ids,
                                     self.protected_tolerance)
        if not ok:
            return False, why
        if dominates(parent.scores or {}, cand.scores or {}, self.val_ids):
            return False, "dominated_by_parent"
        return True, "accepted"

    def step(self, traces: list, clusters: list[str], n_proposals: int = 2,
             n_traces: int = 8) -> list[HarnessCandidate]:
        """One iteration: propose from the current front, evaluate, keep survivors."""
        front = pareto_front(self.pool, self.val_ids) or self.pool[:1]
        accepted = []
        for i in range(n_proposals):
            parent = front[i % len(front)]
            cand = self.propose(parent, traces, clusters, n_traces=n_traces)
            if cand is None:
                continue
            self.evaluate(cand)
            ok, why = self.accept(cand, parent)
            self.pool.append(cand)
            if ok:
                accepted.append(cand)
            else:
                self.rejected.append({"id": cand.id, "reason": why})
        return accepted

    def best(self) -> HarnessCandidate | None:
        front = pareto_front(self.pool, self.val_ids)
        if not front:
            return None
        return max(front, key=lambda c: c.mean or 0.0)

    def summary(self) -> dict:
        front = pareto_front(self.pool, self.val_ids)
        best = self.best()
        return {"pool": len(self.pool), "front": [c.id for c in front],
                "best": (best.id if best else None),
                "best_mean": (best.mean if best else None),
                "rejected": len(self.rejected)}
