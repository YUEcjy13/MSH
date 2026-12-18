"""Build and mix SFT data for full MSH rounds.

The repair export keeps the MSH weight and, when a deployment harness is
supplied, removes same-cluster component text before training.  This is the
implementation of v0.3.1 §5.5 for the full pipeline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from msh.component_data import clean_sft_record
from msh.harness import DeploymentHarness
from msh.splits import splits_path
from msh.splice import to_sft_record
from msh.trace import Trajectory


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def write_jsonl(records: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mix_records(base: list[dict], extra: list[dict], repeat: int = 1) -> list[dict]:
    out = list(base)
    for _ in range(max(repeat, 1)):
        out.extend(extra)
    return out


def export_repair_records(repairs: list[dict], harness: DeploymentHarness | None = None,
                          cluster_by_task: dict[str, str] | None = None,
                          tw: float = 1.0, max_steps: int = 40,
                          clean_components: bool = True,
                          split_map: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """Convert repaired trajectories to SFT records with optional component cleanup."""
    from scripts.export_sft import _initial_messages
    from msh.config import setup_appworld_root
    setup_appworld_root()
    if split_map is None:
        split_map = load_split_map()

    rows: list[dict] = []
    errors: list[dict] = []
    skipped = 0
    for d in repairs:
        if d.get("status") != "repaired" or not d.get("spliced"):
            skipped += 1
            continue
        try:
            tr = Trajectory.from_json(d["spliced"])
            init = _initial_messages(tr.task_id, tr.seed, max_steps, harness=harness)
            rec = to_sft_record(tr, init, tw=tw)
            kappa = float(tr.meta.get("msh_kappa_per_token", 0.0) or 0.0)
            rec["weight"] = math.exp(-max(kappa, 0.0) / max(tw, 1e-9))
            # Never label a record "train" by assumption: the split decides
            # whether it may be trained on at all.
            rec["split"] = split_map.get(tr.task_id, "unknown")
            rec["meta"].update({
                "msh_level": tr.meta.get("msh_level"),
                "msh_k_star": tr.meta.get("msh_k_star"),
                "msh_category": tr.meta.get("msh_category"),
            })
            cluster = (cluster_by_task or {}).get(tr.task_id, tr.meta.get("msh_category"))
            if clean_components and harness is not None and cluster:
                cleaned = clean_sft_record(rec, harness, cluster)
                rec = cleaned.record
                rec["meta"]["component_dropped_segments"] = cleaned.dropped_segments
            rows.append(rec)
        except Exception as e:
            errors.append({"task_id": d.get("task_id"), "error": repr(e)[:300]})
    summary = {"kept": len(rows), "skipped": skipped, "errors": len(errors),
               "error_samples": errors[:5], "tw": tw}
    return rows, summary


def build_round_data(warmstart_path: str | Path, repairs: list[dict],
                     harness: DeploymentHarness | None,
                     cluster_by_task: dict[str, str] | None,
                     out_path: str | Path, tw: float = 1.0,
                     repeat: int = 1, max_steps: int = 40,
                     allow_empty: bool = False) -> dict:
    base = read_jsonl(warmstart_path)
    split_map = load_split_map()
    clean, filter_summary = select_clean_repairs(
        repairs, split_map=split_map, allowed_splits={"train"},
    )
    if not clean and not allow_empty:
        # Training only the warm-start data would silently turn this round into
        # the warm-only control arm while still being reported as an MSH round.
        raise RuntimeError(
            "no replay-clean train-split repair survived the filter; refusing to "
            "train a round that contains no MSH data "
            f"(filter={filter_summary}). Pass allow_empty=True to override."
        )
    extra, summary = export_repair_records(clean, harness, cluster_by_task, tw, max_steps,
                                           split_map=split_map)
    summary["clean_filter"] = filter_summary
    rows = mix_records(base, extra, repeat=repeat)
    write_jsonl(rows, out_path)
    summary.update({"base": len(base), "extra": len(extra), "total": len(rows),
                    "out": str(out_path)})
    Path(out_path).with_suffix(Path(out_path).suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1)
    )
    return summary


def load_split_map(path: str | Path | None = None) -> dict[str, str]:
    from msh.config import PROJECT_ROOT
    p = Path(path) if path is not None else splits_path()
    m = json.loads(Path(p).read_text())
    out = {}
    for split in ("train", "dev_val", "dev_sel", "dev_sel_ext", "dev_sel_official", "transfer_eval", "test_normal", "test_challenge"):
        for tid in m.get(split, []):
            out[tid] = split
    return out


def select_clean_repairs(repairs: list[dict], require_replay_clean: bool = True,
                         dedupe: bool = True, split_map: dict[str, str] | None = None,
                         allowed_splits: set[str] | tuple[str, ...] | None = None) -> tuple[list[dict], dict]:
    """Keep repaired records; optionally require a clean verifier replay.

    A record with ``replay_success=true`` but non-empty ``replay_mismatch`` is
    still excluded: the spliced history is not reproducible, so it is unsafe
    as imitation data.
    """
    kept, seen = [], set()
    skipped_status = skipped_replay = skipped_split = skipped_help = duplicates = 0
    for d in repairs:
        if d.get("status") != "repaired" or not d.get("spliced"):
            skipped_status += 1
            continue
        if require_replay_clean:
            v = d.get("verify") or {}
            if not v.get("replay_success") or v.get("replay_mismatch"):
                skipped_replay += 1
                continue
            if v.get("help_in_history"):
                # The spliced history still quotes the removed help: training on
                # it would teach the model to rely on a cue that is absent at
                # deployment (proposal §4.6 "提示残留").
                skipped_help += 1
                continue
        tid = str(d.get("task_id", ""))
        if allowed_splits is not None and split_map is not None:
            if split_map.get(tid) not in set(allowed_splits):
                skipped_split += 1
                continue
        if dedupe and tid in seen:
            duplicates += 1
            continue
        seen.add(tid)
        kept.append(d)
    return kept, {"kept": len(kept), "skipped_status": skipped_status,
                  "skipped_replay": skipped_replay, "skipped_help": skipped_help,
                  "skipped_split": skipped_split, "duplicates": duplicates}


def make_repair_only(record: dict) -> dict:
    """Keep context up to the decisive repair action; supervise only that action.

    Full spliced trajectories are longer than the 12K training window for many
    AppWorld tasks.  Head+tail truncation can drop the decisive action even
    though it is the only token span MSH wants to teach.  This builder keeps the
    actual deployment context as a prefix (labels masked) and puts the repair
    action at the end, so the tail window always contains it.
    """
    k = record.get("meta", {}).get("msh_k_star")
    if k is None:
        return dict(record)
    msgs = record.get("messages", [])
    # ``assistant_loss`` contains only trajectory steps; the initial chat may
    # already contain assistant few-shot exemplars.  Index k* into trajectory
    # segments, not into all assistant messages.
    segs = list(record.get("assistant_loss", []))
    if k < 0 or k >= len(segs):
        return dict(record)
    seg = segs[k]
    aidx = seg.get("message_index")
    if aidx is None:
        return dict(record)
    out = dict(record)
    out["messages"] = [dict(m) for m in msgs[:aidx + 1]]
    out["assistant_loss"] = [dict(seg)]
    out["meta"] = dict(record.get("meta", {}))
    out["meta"]["repair_only"] = True
    out["meta"]["repair_message_index"] = aidx
    return out


def make_repair_suffix(record: dict, prefix_messages: int = 4) -> dict:
    """Keep initial task, a short recent prefix, a*, and the successful suffix.

    The decisive action is placed immediately after the retained prefix, so it
    remains in the head window; the successful suffix stays in the tail window.
    Only a* and suffix assistant turns are supervised.
    """
    segs = list(record.get("assistant_loss", []))
    k = record.get("meta", {}).get("msh_k_star")
    if k is None or k < 0 or k >= len(segs):
        return dict(record)
    msgs = record.get("messages", [])
    aidx = segs[k].get("message_index")
    if aidx is None:
        return dict(record)
    first_seg = segs[0].get("message_index", 0)
    initial = [dict(m) for m in msgs[:first_seg]]
    start = max(first_seg, aidx - max(int(prefix_messages), 0))
    # Keep a user observation immediately before a* when possible.
    if start > first_seg and msgs[start].get("role") == "assistant":
        start -= 1
    prefix = [dict(m) for m in msgs[start:aidx]]
    body = [dict(m) for m in msgs[aidx:]]
    out = dict(record)
    out["messages"] = initial + prefix + body
    kept = []
    for seg in segs[k:]:
        s2 = dict(seg)
        # only the decisive action carries its kappa weight; suffix is ordinary
        if s2.get("message_index") != aidx:
            s2["weight"] = 1.0
        kept.append(s2)
    # Re-index message_index after removing middle prefix messages.
    shift = len(initial) + len(prefix) - aidx
    shifted = []
    for seg in kept:
        s2 = dict(seg)
        s2["message_index"] = int(seg["message_index"]) + shift
        shifted.append(s2)
    out["assistant_loss"] = shifted
    out["meta"] = dict(record.get("meta", {}))
    out["meta"]["repair_suffix"] = True
    out["meta"]["repair_prefix_messages"] = len(prefix)
    return out
