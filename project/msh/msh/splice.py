"""Splice export + re-verification (plan_P0 T8, v0.3.1 §4.6).

A spliced trajectory is already a real unaided episode (student prefix,
a* at step k*, unaided continuation) whose stored history contains no help.
This module (1) re-verifies it by full replay and (2) exports it as SFT data
with an assistant-only loss mask; at k* the thought text is masked if it refers
to the removed help.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from msh.agent import ReactCodeAgent
from msh.trace import Trajectory

HELP_REFERENCE = re.compile(r"\b(hint|note|feedback|as (suggested|instructed|noted))\b|提示|根据", re.IGNORECASE)


def verify_spliced(traj: Trajectory, harness_suffix: str = "", obs_hook=None,
                   max_steps: int | None = None) -> dict:
    """Replay every step from the reset state; the result must still be a success and contain no help text.

    ``harness_suffix`` / ``obs_hook`` must match the deployment harness the
    trajectory was produced under.  With the default (empty) harness any
    trajectory generated under a non-empty H_t reports spurious mismatches.
    """
    kwargs = {"harness_suffix": harness_suffix, "obs_hook": obs_hook}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    agent = ReactCodeAgent(**kwargs)
    re_ = agent.run_episode(traj.task_id, policy=None, prefix=traj.steps, seed=traj.seed)
    help_texts = [s.help_text for s in traj.steps if s.help_text]
    history = "".join(s.assistant + s.output for s in traj.steps)
    leaked = [h for h in help_texts if h and h.strip() and h.strip()[:60] in history]
    return {"replay_success": bool(re_.success), "replay_mismatch": re_.meta["replay_mismatch"],
            "help_in_history": bool(leaked), "harness_suffix": harness_suffix}


def to_sft_record(traj: Trajectory, initial_messages: list[dict], tw: float = 1.0) -> dict:
    """Build an SFT record; mark the repaired step with w=exp(-kappa_per_token/Tw).

    Only the repaired action's tokens get the weight; prefix and continuation
    tokens stay at 1.0 (v0.3.1 eq. (3)). Warm-start records have no
    ``msh_k_star`` and therefore no explicit weight.
    """
    msgs = [dict(m) for m in initial_messages]
    segments = []  # {"message_index", "mode", optional "weight"}
    k_star = traj.meta.get("msh_k_star")
    kappa = float(traj.meta.get("msh_kappa_per_token") or 0.0)
    repair_weight = math.exp(-max(kappa, 0.0) / max(tw, 1e-9))
    for i, s in enumerate(traj.steps):
        msgs.append({"role": "assistant", "content": s.assistant + "\n\n"})
        mode = "full"
        if s.help_level is not None and HELP_REFERENCE.search(s.assistant.split("```python")[0]):
            mode = "code_only"
        segment = {"message_index": len(msgs) - 1, "mode": mode}
        if k_star is not None and i == k_star:
            segment["weight"] = round(repair_weight, 8)
        segments.append(segment)
        nl = "" if s.output.endswith("\n") else "\n"
        msgs.append({"role": "user", "content": "Output:\n```\n" + s.output + nl + "```\n\n"})
    return {
        "task_id": traj.task_id,
        "messages": msgs,
        "assistant_loss": segments,
        "meta": {k: traj.meta.get(k) for k in ("msh_k_star", "msh_level", "msh_kappa_per_token", "msh_category")},
    }


def export_jsonl(records: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
