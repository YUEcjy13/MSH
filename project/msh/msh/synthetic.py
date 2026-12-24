"""Synthetic emission benchmark: decision count x formatting length.

Why this exists
---------------
Three things block a clean test of the emission barrier on AppWorld:

1. **Length is confounded with complexity.**  A 500-token action is long because
   the repair needed that much code, so "length" and "number of decisions" move
   together and cannot be separated (E9 tried and the teacher could not produce a
   short repair at all).
2. **The sample is selected.**  The 17 verified repairs are the ones the ladder
   could verify, so any proportion over them is conditional on that selection.
3. **$\\ell_{\\mathcal{K}}$ is heuristic.**  On AppWorld the decision-token subset
   comes from a token classifier, and E38 showed the K ratio is not constant
   (0.31-0.88), so the split is a judgement call.

Here the corrective action $a^\\star$ is *constructed* with two orthogonal
factors -- **D decisions** and **F formatting tokens** -- and every character is
tagged at generation time, so the decision subset is exact by construction rather
than classified afterwards.

The falsifiable predictions the grid tests:

* $\\ell_{\\mathcal{K}}$ depends on **D only**, not on F;
* $\\ell$ depends on **both**;
* post-training emission success (judged on decision content, formatting
  invariant) depends on **D only**;
* literal exact match depends on **both**, and is much lower.

If the first three hold, "action length" is really "decision count" and the
$\\ell \\approx 0.6L$ relation we measured on AppWorld is a within-population
correlation rather than a law.  If they fail, the barrier is about length itself
and the AppWorld relation generalises.

Three flaws in the first version of this grid, found by the first run (E40), and
what changed:

1. **The target was scored unfenced.**  The prompt demanded a ```python block
   but ``a*`` was scored as bare code, so the fence mismatch landed on the first
   action token.  In the short format that token is an API name (a decision
   token); in the long format it is a comment (a formatting token).  That
   asymmetry alone can produce "ell_K is lower in the long cells".
2. **The formatting factor leaked decision information.**  ``# step i of n`` is a
   pointer into the instruction's ordered list, so it primes which call comes
   next.  It is now constant text.
3. **The instruction listed the calls verbatim**, so emitting was copying: D was
   not a decision-count factor at all (ell was flat at ~65 for D=1/3/10) and
   zero-shot decision_match was 1.00 in every cell.  The operations are now
   described in natural language and the model picks each API out of a catalogue.

The generator and the matcher are pure CPU; only scoring needs the model.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------- catalog
# Deliberately not AppWorld's API names: the point is a self-contained task, and
# reusing AppWorld names would invite the model to recall AppWorld conventions.
APIS = (
    ("ledger.post", ("account", "amount")),
    ("inventory.reserve", ("sku", "qty")),
    ("notify.dispatch", ("channel", "template")),
    ("schedule.book", ("resource", "slot")),
    ("billing.charge", ("customer", "amount")),
    ("catalog.publish", ("item", "region")),
    ("ticket.assign", ("ticket", "owner")),
    ("audit.record", ("actor", "event")),
    ("shipment.hold", ("parcel", "reason")),
    ("profile.verify", ("user", "method")),
    ("quota.raise", ("tenant", "limit")),
    ("report.file", ("period", "format")),
)

CHANNELS = ("email", "sms", "push", "webhook")
REGIONS = ("eu-west", "us-east", "ap-south", "sa-east")
REASONS = ("damaged", "customs", "address", "payment")
METHODS = ("totp", "sms", "backup_code", "hardware_key")
FORMATS = ("csv", "parquet", "json", "xlsx")
OWNERS = ("avery", "blair", "casey", "devon")

# Natural-language phrasing of each operation.  Deliberately lexically distant
# from the API name and the parameter names: if the instruction said "post", the
# model would pick ``ledger.post`` by surface match and the grid would have no
# headroom (which is exactly what the first version did).
_DESCRIBE = {
    "ledger.post": "record a debit of {amount} on the account of {account}",
    "inventory.reserve": "set aside {qty} units of {sku} from stock",
    "notify.dispatch": "deliver the {template} message through {channel}",
    "schedule.book": "lock in {resource} for the {slot} window",
    "billing.charge": "collect {amount} from {customer}",
    "catalog.publish": "make item {item} live in {region}",
    "ticket.assign": "hand ticket {ticket} to {owner}",
    "audit.record": "log event {event} under actor {actor}",
    "shipment.hold": "stop parcel {parcel} for reason {reason}",
    "profile.verify": "confirm the identity of {user} via {method}",
    "quota.raise": "lift the cap for tenant {tenant} to {limit}",
    "report.file": "submit the {period} statement as {format}",
}


def catalog_text() -> str:
    """The API catalogue shown to the model, so choosing an API is a real decision."""
    lines = ["Available operations (name(parameters)):"]
    for api, params in APIS:
        lines.append(f"  {api}({', '.join(params)})")
    return "\n".join(lines)


def _value_for(param: str, rng: random.Random) -> str:
    """A short literal for a parameter.  Values are decision content."""
    if param in ("account", "customer", "user", "tenant", "owner", "actor"):
        return rng.choice(OWNERS)
    if param == "amount":
        return f"{rng.randint(20, 980)}.{rng.choice(('00', '50', '25'))}"
    if param in ("sku", "item", "parcel", "ticket"):
        return f"{rng.choice(('AX', 'BX', 'CX', 'DX'))}{rng.randint(100, 999)}"
    if param == "qty":
        return str(rng.randint(1, 40))
    if param == "channel":
        return rng.choice(CHANNELS)
    if param == "template":
        return f"tpl_{rng.randint(10, 99)}"
    if param in ("resource", "slot"):
        return f"{rng.choice(('room', 'bay', 'desk'))}_{rng.randint(1, 20)}"
    if param == "region":
        return rng.choice(REGIONS)
    if param == "reason":
        return rng.choice(REASONS)
    if param == "method":
        return rng.choice(METHODS)
    if param == "period":
        return f"2026Q{rng.randint(1, 4)}"
    if param == "format":
        return rng.choice(FORMATS)
    if param == "event":
        return f"evt_{rng.randint(1000, 9999)}"
    return f"v{rng.randint(10, 99)}"


# ------------------------------------------------------------------- structure
@dataclass
class SyntheticAction:
    """One corrective action with exact decision/format tagging."""

    text: str
    # (start, end) character spans that are decision content: API names,
    # parameter names, parameter values.  Everything else is formatting.
    decision_spans: list[tuple[int, int]] = field(default_factory=list)
    n_decisions: int = 0
    fmt: str = "short"
    # the required decision content, in order: (api, {param: value})
    calls: list[tuple[str, dict]] = field(default_factory=list)
    instruction: str = ""

    @property
    def n_chars(self) -> int:
        return len(self.text)

    def decision_char_ratio(self) -> float:
        if not self.text:
            return 0.0
        covered = sum(e - s for s, e in self.decision_spans)
        return covered / len(self.text)


@dataclass
class SyntheticTask:
    """A context plus the action that should be emitted at it."""

    task_id: str
    instruction: str
    action: SyntheticAction
    n_decisions: int
    fmt: str


def _spans_of(text: str, needle: str, start: int = 0) -> list[tuple[int, int]]:
    out, i = [], start
    while True:
        j = text.find(needle, i)
        if j < 0:
            return out
        out.append((j, j + len(needle)))
        i = j + len(needle)


def make_action(rng: random.Random, n_decisions: int, fmt: str) -> SyntheticAction:
    """Build $a^\\star$ with exactly ``n_decisions`` API calls.

    ``fmt='long'`` adds comments, blank lines and verbose local variable names.
    It never changes an API name, a parameter name or a parameter value, so the
    decision content is identical between the two formats -- that is what makes
    D and F orthogonal.
    """
    if n_decisions < 1:
        raise ValueError("n_decisions must be >= 1")
    if fmt not in ("short", "long"):
        raise ValueError(f"fmt must be short|long, got {fmt!r}")
    apis = [rng.choice(APIS) for _ in range(n_decisions)]
    calls = []
    for api, params in apis:
        args = {p: _value_for(p, rng) for p in params}
        calls.append((api, args))

    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0

    def emit(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    def emit_decision(s: str) -> None:
        start = pos
        emit(s)
        spans.append((start, pos))

    if fmt == "long":
        emit("# Resolve the request below in the order the systems expect.\n")
        emit("# Every call must use the exact arguments given in the instruction.\n\n")

    for i, (api, args) in enumerate(calls):
        if fmt == "long":
            # Constant text on purpose.  The first version emitted
            # "# step i of n", which is a pointer into the instruction's ordered
            # list and therefore leaks which call comes next -- that leak, not
            # formatting as such, is the likely reason the long cells showed a
            # *lower* ell_K than the short ones.
            emit("# --- next entry ---\n")
            emit("result = None\n")
        emit_decision(api)
        emit("(")
        for j, (k, v) in enumerate(sorted(args.items())):
            if j:
                emit(", ")
            emit_decision(k)
            emit("=")
            emit_decision(v)
        emit(")")
        emit("\n")
        if fmt == "long":
            emit("if result is None:\n")
            emit("    pass  # the call above is the decision; the guard is formatting\n")
            emit("\n")

    text = "".join(parts)
    return SyntheticAction(text=text, decision_spans=spans, n_decisions=n_decisions,
                           fmt=fmt, calls=calls)


def make_instruction(calls: list[tuple[str, dict]], rng: random.Random) -> str:
    """A spec the model has to follow exactly, so zero-shot success is not free.

    The operations are described in natural language and the API names are
    **not** given: the model has to pick each one out of the catalogue in the
    system prompt.  Each call is therefore an independent retrieval decision, so
    difficulty accumulates with D -- the first version listed the calls verbatim,
    which made D a copy-the-rest-of-the-list factor with flat ell.
    """
    lines = ["Carry out these operations in this order, using exactly these values:"]
    for api, args in calls:
        lines.append("  - " + _DESCRIBE[api].format(**args))
    lines.append("Do not add, drop or reorder any operation.")
    return "\n".join(lines)


def make_task(rng: random.Random, n_decisions: int, fmt: str, idx: int) -> SyntheticTask:
    action = make_action(rng, n_decisions, fmt)
    instruction = make_instruction(action.calls, rng)
    action.instruction = instruction
    return SyntheticTask(task_id=f"syn_d{n_decisions}_{fmt}_{idx:03d}",
                         instruction=instruction, action=action,
                         n_decisions=n_decisions, fmt=fmt)


# ------------------------------------------------------------------- emission
# The task asks for "one ```python block and nothing else", so the target that
# must be scored is the *fenced* block.  The first version scored the bare code
# while the prompt demanded a fence, which put the fence mismatch on the first
# action token in the short format (an API name, i.e. a decision token) and on a
# comment in the long format (a formatting token) -- an asymmetry that inflated
# ell_K(short) relative to ell_K(long) for reasons that have nothing to do with
# D or F.  AppWorld does not have this problem: ``msh.agent.extract_code`` keeps
# the fence in the assistant message, so a* is always scored fenced there.
FENCE_OPEN = "```python\n"
FENCE_CLOSE = "\n```"


def fenced(code: str) -> str:
    """The exact assistant message the model is asked to produce."""
    return FENCE_OPEN + code + FENCE_CLOSE


def make_grid(n_per_cell: int = 20, d_values=(1, 3, 10),
              f_values=("short", "long"), seed: int = 20261224) -> list[SyntheticTask]:
    """The (D, F) grid.  One RNG stream per cell so cells stay comparable."""
    tasks = []
    for d in d_values:
        for f in f_values:
            rng = random.Random(f"{seed}-{d}-{f}")
            for i in range(n_per_cell):
                tasks.append(make_task(rng, d, f, i))
    return tasks


# --------------------------------------------------------------------- matching
_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
_KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^,]+)")


def decision_content(code: str) -> list[tuple[str, dict]]:
    """Parse emitted code into ordered ``(api, {param: value})`` calls.

    Comments and whitespace are ignored, so the result is formatting invariant --
    which is exactly what lets the grid test whether F matters for emission.
    """
    stripped = "\n".join(line.split("#", 1)[0] for line in code.splitlines())
    out = []
    for m in _CALL_RE.finditer(stripped):
        api = m.group(1)
        args = {}
        for kv in _KV_RE.finditer(m.group(2)):
            args[kv.group(1).strip()] = kv.group(2).strip().strip("'\"")
        out.append((api, args))
    return out


def emission_success(emitted: str, required: list[tuple[str, dict]]) -> bool:
    """True when the emitted code carries the required decision content.

    Order matters (the instruction says so); formatting does not.
    """
    got = decision_content(emitted)
    if len(got) != len(required):
        return False
    for (ga, gargs), (ra, rargs) in zip(got, required):
        if ga != ra:
            return False
        for k, v in rargs.items():
            if str(gargs.get(k)) != str(v):
                return False
    return True


def literal_match(emitted: str, target: str) -> bool:
    """Exact string match after stripping trailing whitespace -- the strict metric."""
    return emitted.strip() == target.strip()


# ------------------------------------------------------------------- token maps
def char_spans_of_decisions(action: SyntheticAction) -> list[tuple[int, int]]:
    return list(action.decision_spans)


def token_is_decision(char_start: int, char_end: int,
                      action: SyntheticAction) -> bool:
    """Whether a model token overlaps decision content.

    Tokeniser-agnostic on purpose: the caller passes the token's character span,
    so the split does not depend on how the model happens to tokenise.
    """
    for s, e in action.decision_spans:
        if char_start < e and char_end > s:
            return True
    return False
