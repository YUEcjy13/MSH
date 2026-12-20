"""Coarse failure taxonomy used as the clustering key.

Why this module exists
----------------------
The locator writes a **free-form** ``snake_case`` category per state
(``msh/ladder.py``: ``"category": "<short snake_case error category>"``), so on the
B2 32-state panel 22 states produced **19 distinct labels** and the largest
cluster had **2** states -- below ``Externalizer(n_min=3)``.  That is the
structural reason no harness component was ever proposed: the externalisation
path never had a cluster to work with, independently of the acceptance gate.

Clustering on a closed coarse class gives clusters of 3-4 states, which is what
the externaliser needs to synthesise a *generalisable* component.  The fine label
is kept (in the evidence, the component text and the reports) so nothing is
lost; only the clustering key changes.

The mapping is deliberately keyword based and deterministic so that **existing
repair records can be re-clustered without re-running the ladder** (the fine
label is already stored in ``repairs.json``).
"""

from __future__ import annotations

COARSE_CLASSES = (
    "auth_or_token",
    "wrong_endpoint_or_param",
    "premature_completion",
    "incomplete_aggregation",
    "wrong_filter_or_selection",
    "wrong_write_semantics",
    "wrong_output_format",
    "wrong_action_choice",
    "other",
)

# First match wins, so order matters: put the specific classes before the generic
# ones.  The labels below are the ones the locator actually produced on the B2
# panel (see runs/b2/s3/p0_answers.json), plus the obvious synonyms.
_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("auth_or_token", ("auth", "token", "login", "credential", "password",
                       "access_token", "unauthorized")),
    ("wrong_action_choice", ("wrong_action", "deny_instead", "approve_instead",
                             "action_choice")),
    ("wrong_endpoint_or_param", ("endpoint", "api_parameter", "api_param",
                                 "wrong_api", "parameter", "argument")),
    ("premature_completion", ("premature", "unverified", "early_stop",
                              "marked_failed", "failure_completion",
                              "task_failure", "gave_up")),
    ("incomplete_aggregation", ("pagination", "manifest", "incomplete",
                                "missing_page", "partial", "library_processing",
                                "aggregation", "collect")),
    ("wrong_filter_or_selection", ("filter", "selection", "coworker",
                                   "existing_review", "wrong_item",
                                   "missing_existing")),
    ("wrong_write_semantics", ("overwrite", "append", "update_content",
                               "write", "edit_content")),
    ("wrong_output_format", ("format", "response_structure", "response_handling",
                             "report", "structure", "output")),
)


def coarse_category(fine: str | None) -> str:
    """Map a free-form locator category to one of :data:`COARSE_CLASSES`.

    Unknown labels fall back to ``"other"``; they are still clustered together,
    which is what makes the mapping safe for labels we have not seen yet.
    """
    text = (fine or "").strip().lower()
    if not text or text == "unlocated":
        return "other"
    for cls, keys in _KEYWORDS:
        if any(k in text for k in keys):
            return cls
    return "other"


def coarse_counts(fine_categories) -> dict[str, int]:
    """Histogram of coarse classes, for reports and for the n_min check."""
    out: dict[str, int] = {}
    for fine in fine_categories:
        out[coarse_category(fine)] = out.get(coarse_category(fine), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))
