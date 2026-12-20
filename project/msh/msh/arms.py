"""Build per-arm SFT datasets from one shared repair run.

Why this module exists
----------------------
The core RQ1 comparison (MSH vs fixed L0..L4 vs random vs selection-signal
ablations) must not re-run the expensive repair search once per arm: that would
multiply GPU/teacher cost by the number of arms *and* break the pairing, since
each run draws different samples.  Instead a single ``full_ladder`` repair run
exports the spliced trajectory of **every** accepted level
(``Repairer(export_all_levels=True)``), and the arms are pure data-selection
functions over those records.  All arms therefore see the same states, the same
sampled actions and the same continuations, and differ only in which level's
repair they train on.

Arms
----
``warm_only``      no repair data at all (the control that separates "MSH data
                   helps" from "one more epoch on warm-start helps")
``msh``            minimal kappa among the accepted levels
``L0``..``L4``     fixed level; a state contributes only if that level produced
                   a replay-clean repair
``random``         a random accepted level per state
``dependence`` / ``rarity`` / ``level``
                   selection-signal ablations (same candidate set, other key)
``kappa_shuffled`` MSH's states, but kappa permuted across states: same weight
                   distribution, no relation to the level
``unweighted``     MSH's states with w = 1
``keep_help``      MSH's states, but the help message is **kept** in the training
                   context at k* instead of being removed.  PSP (cross-view
                   collapse), HAT (cue dropout) and Scaf-GRPO/SAGE all report
                   that keeping the cue is a strong baseline, so MSH's splicing
                   must be compared against it rather than against a strawman.

Only replay-clean, train-split repairs are used, exactly as in
``sft_data.select_clean_repairs``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

ARMS = ("warm_only", "msh", "L0", "L1", "L2", "L3", "L4", "random",
        "dependence", "rarity", "level", "kappa_shuffled", "unweighted",
        "keep_help")


# ----------------------------------------------------------------- selection
def kappa_total(lr: dict) -> float | None:
    """Sequence-level kappa (nats) of one level result.

    ``LevelResult.kappa`` is the ``asdict`` of ``KappaEstimate``, whose ``kappa``
    field is the **sequence-level** divergence of eq. (1); ``kappa_per_token`` is
    that value divided by the mean action length.  The two are not
    interchangeable for gating: the probability that the student emits the action
    verbatim at temperature 1.0 is ``exp(-kappa)``, so a per-token gate of 0.5
    admits a 500-token action with ``exp(-250)`` emission probability.  E13/S3
    measured exactly that failure (8 of 17 msh records had per-token kappa
    0.9-1.6 over 200-550 tokens).
    """
    k = lr.get("kappa")
    if isinstance(k, dict) and k.get("kappa") is not None:
        return float(k["kappa"])
    pt = lr.get("kappa_per_token")
    if pt is None:
        return None
    mt = float(k.get("mean_tokens", 0.0) or 0.0) if isinstance(k, dict) else 0.0
    return float(pt) * mt if mt else None


def _level_key(lr: dict, arm: str, kappa_metric: str = "per_token") -> float | None:
    """Value the arm minimises for this level (None if it cannot be computed)."""
    if arm in ("msh", "kappa_shuffled", "unweighted", "keep_help"):
        if kappa_metric == "total":
            return kappa_total(lr)
        return lr.get("kappa_per_token")
    if arm in ("dependence", "rarity"):
        k = lr.get("kappa") or {}
        if not k:
            return None
        if arm == "dependence":
            return float(k.get("dependence", 0.0)) / max(float(k.get("mean_tokens", 1.0)), 1.0)
        return float(k.get("rarity", 0.0))
    if arm == "level":
        return float(lr.get("level", 0))
    return None


def clean_levels(repair: dict) -> list[dict]:
    """Levels of one repair record that carry a replay-clean spliced trajectory."""
    out = []
    for lr in repair.get("levels", []) or []:
        if not lr.get("spliced"):
            continue
        v = lr.get("verify") or repair.get("verify") or {}
        if not v.get("replay_success") or v.get("replay_mismatch") or v.get("help_in_history"):
            continue
        out.append(lr)
    return out


def select_arm_states(repairs: list[dict], arm: str, seed: int = 20261214,
                      kappa_max: float | None = None,
                      kappa_metric: str = "per_token",
                      kappa_total_max: float | None = None) -> list[dict]:
    """Pick one level per repaired state according to ``arm``.

    Returns a list of ``{"task_id", "level", "kappa_per_token", "kappa_total",
    "weight_kappa", "lr"}`` in input order (one entry per state at most),
    deterministic for a given ``seed``.

    ``kappa_metric`` selects what the kappa-driven arms minimise: ``per_token``
    (the historical behaviour) or ``total`` (sequence level, see
    :func:`kappa_total`).  ``kappa_max`` gates on the per-token value,
    ``kappa_total_max`` on the sequence-level one; both drop the state entirely
    rather than falling back to another level, because a state whose *best*
    action already exceeds the gate must not be internalised.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if kappa_metric not in ("per_token", "total"):
        raise ValueError(f"kappa_metric must be per_token|total, got {kappa_metric!r}")
    if arm == "warm_only":
        return []
    rng = random.Random(seed)
    picked: list[dict] = []
    for rep in repairs:
        # A multi_step/partial record can contain an accepted rung from an
        # intermediate iteration, but the final chain did not repair the task.
        # ``sft_data.select_clean_repairs`` excludes these, so the arm builder
        # must use the same eligibility rule.
        if rep.get("status") != "repaired":
            continue
        levels = clean_levels(rep)
        if not levels:
            continue
        if arm in ("L0", "L1", "L2", "L3", "L4"):
            want = int(arm[1])
            cand = [lr for lr in levels if int(lr.get("level", -1)) == want]
            if not cand:
                continue
            chosen = cand[0]
        elif arm == "random":
            chosen = levels[rng.randrange(len(levels))]
        else:
            keyed = [(k, lr) for lr in levels
                     if (k := _level_key(lr, arm, kappa_metric)) is not None]
            if not keyed:
                continue
            chosen = min(keyed, key=lambda kl: (kl[0], int(kl[1].get("level", 0))))[1]
        kappa = chosen.get("kappa_per_token")
        ktotal = kappa_total(chosen)
        if kappa_max is not None and kappa is not None and kappa > kappa_max:
            continue
        if kappa_total_max is not None and ktotal is not None and ktotal > kappa_total_max:
            continue
        picked.append({"task_id": rep.get("task_id"), "level": int(chosen.get("level", -1)),
                       "kappa_per_token": kappa, "kappa_total": ktotal, "lr": chosen})
    if arm == "kappa_shuffled" and picked:
        kappas = [p["kappa_per_token"] for p in picked]
        rng.shuffle(kappas)
        for p, k in zip(picked, kappas):
            p["weight_kappa"] = k
    else:
        for p in picked:
            p["weight_kappa"] = p["kappa_per_token"]
    return picked


# ------------------------------------------------------------------- budget
def supervised_chars(record: dict) -> int:
    """Character length of the supervised assistant segments (tokenizer-free proxy)."""
    msgs = record.get("messages", [])
    total = 0
    for seg in record.get("assistant_loss", []):
        idx = seg.get("message_index")
        if idx is None or idx >= len(msgs):
            continue
        mode = seg.get("mode", "full")
        content = msgs[idx].get("content", "")
        if mode == "code_only":
            content = content.split("```python", 1)[-1]
        total += len(content)
    return total


def pad_to_budget(base: list[dict], extra: list[dict], target: int | None) -> tuple[list[dict], dict]:
    """Repeat warm-start records (round-robin) until the supervised budget is met.

    Equalising the supervised budget keeps the number of optimizer steps
    comparable across arms; otherwise an arm with more repair data also gets
    more gradient updates and the comparison is confounded.
    """
    rows = list(base) + list(extra)
    base_chars = sum(supervised_chars(r) for r in base)
    extra_chars = sum(supervised_chars(r) for r in extra)
    added = 0
    if target and base and base_chars + extra_chars < target:
        i = 0
        while base_chars + extra_chars < target and added < 50 * max(len(base), 1):
            rows.append(base[i % len(base)])
            base_chars += supervised_chars(base[i % len(base)])
            added += 1
            i += 1
    return rows, {"base_records": len(base), "repair_records": len(extra),
                  "padded_base_records": added,
                  "supervised_chars_base": base_chars,
                  "supervised_chars_repair": extra_chars,
                  "supervised_chars_total": base_chars + extra_chars,
                  "target": target}


def allocate_budget(base: list[dict], extra: list[dict], target: int | None,
                    repair_share: float = 0.0, max_repeat: int = 64,
                    seed: int = 20261214) -> tuple[list[dict], dict]:
    """Fill a *fixed* supervised budget with a chosen share of repair data.

    Why this exists: ``pad_to_budget`` equalises the budget by *adding* warm-start
    repeats, so every arm keeps the whole warm-start set and the repair records
    are simply appended.  With 17 ``repair_only`` records (one decisive action
    each, ~0.5k supervised characters) that makes the repair share ~1% of the
    supervised budget, which a 1-epoch LoRA cannot act on: S3 measured
    MSH - warm_only = -0.08pp with 17 such records.  The share, not the record
    count, is the dose, so it has to be an explicit knob.

    ``allocate_budget`` keeps the total supervised characters fixed and varies
    the mix instead: repair records are repeated until they cover
    ``repair_share`` of the budget, and the warm-start part is subsampled
    (deterministically, given ``seed``) to fill the rest.  Every arm built this
    way therefore sees the same number of supervised characters and the same
    number of optimizer steps, and differs only in how much of that budget is
    repair signal.  ``repair_share=0`` reproduces ``warm_only``.

    The warm-start subsample is a greedy fill of a fixed shuffle, so the record
    set is deterministic for a given ``seed`` and comparable across shares.  The
    total lands within one warm-start record of ``target``; the realised share is
    reported as ``repair_share_actual`` and is the number to report.
    """
    if not 0.0 <= repair_share < 1.0:
        raise ValueError(f"repair_share must be in [0, 1), got {repair_share}")
    base_chars = [supervised_chars(r) for r in base]
    extra_chars = [supervised_chars(r) for r in extra]
    total_base, total_extra = sum(base_chars), sum(extra_chars)
    if target is None or not base:
        rows = list(base) + list(extra)
        return rows, {"mode": "unbudgeted", "base_records": len(base),
                      "repair_records": len(extra), "repair_rows": len(extra),
                      "repair_repeats": 1,
                      "supervised_chars_base": total_base,
                      "supervised_chars_repair": total_extra,
                      "supervised_chars_total": total_base + total_extra,
                      "repair_share_target": repair_share,
                      "repair_share_actual": (total_extra / (total_base + total_extra)
                                              if total_base + total_extra else 0.0),
                      "target": target}

    want_extra = int(target * repair_share)
    rows_extra: list[dict] = []
    repeats = 0
    if extra and want_extra > 0:
        repeats = min(max_repeat, max(1, math.ceil(want_extra / max(total_extra, 1))))
        for _ in range(repeats):
            rows_extra.extend(extra)
    used_extra = sum(supervised_chars(r) for r in rows_extra)
    remaining = max(target - used_extra, 0)

    order = list(range(len(base)))
    random.Random(seed).shuffle(order)
    rows_base: list[dict] = []
    acc = 0
    for i in order:
        # greedy fill: keep a record when it still fits, always keep at least one
        if not rows_base or acc + base_chars[i] <= remaining:
            rows_base.append(base[i])
            acc += base_chars[i]
    rows = rows_base + rows_extra
    total = acc + used_extra
    return rows, {"mode": "fixed_mix", "base_records": len(rows_base),
                  "base_records_available": len(base),
                  "repair_records": len(extra), "repair_rows": len(rows_extra),
                  "repair_repeats": repeats,
                  "supervised_chars_base": acc,
                  "supervised_chars_repair": used_extra,
                  "supervised_chars_total": total,
                  "repair_share_target": repair_share,
                  "repair_share_actual": (used_extra / total if total else 0.0),
                  "target": target}


def _action_only(record: dict) -> dict:
    """Supervise only the code block of every segment, leaving the thought text free.

    A repair action is written by the teacher, so its surrounding thought is the
    teacher's wording, not the student's.  CoT-Proxy (2611.33148, AppWorld +
    Qwen3-4B) measured exactly this: keeping the teacher's visible text drops the
    action-only variant to 5.0% -- **below the untrained 7.3%** -- while cropping
    the response to the parsed action gives 17.9%.  Our repair records are
    ``thought + ```python ... ``` `` and are supervised in ``full`` mode, i.e. we
    are in the configuration that was measured to be actively harmful.

    Segments without a code fence keep ``full`` (there is nothing to isolate).
    """
    out = dict(record)
    msgs = record.get("messages", [])
    segs = []
    for seg in record.get("assistant_loss", []):
        s2 = dict(seg)
        idx = s2.get("message_index")
        content = msgs[idx].get("content", "") if idx is not None and idx < len(msgs) else ""
        if "```python" in content or "```" in content:
            s2["mode"] = "code_only"
        segs.append(s2)
    out["assistant_loss"] = segs
    out["meta"] = dict(record.get("meta", {}))
    out["meta"]["action_only"] = True
    return out


def dataset_digest(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, ensure_ascii=False, sort_keys=True).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------- env-backed
def build_arm_dataset(arm: str, repairs: list[dict], warmstart_path: str | Path,
                      out_path: str | Path, tw: float = 1.0, seed: int = 20261214,
                      target_chars: int | None = None, kappa_max: float | None = None,
                      max_steps: int = 40, repair_only: bool = True,
                      split_map: dict[str, str] | None = None,
                      allowed_splits: set[str] | tuple[str, ...] = ("train",),
                      harness=None, repair_share: float | None = None,
                      kappa_metric: str = "per_token",
                      kappa_total_max: float | None = None,
                      view: str = "repair_only",
                      action_only: bool = False) -> dict:
    """Materialise one arm's JSONL and its summary.

    Requires AppWorld (for the initial chat messages), so this runs on the
    cluster; the selection and budgeting logic above is CPU-testable.

    ``repair_share`` switches the budget from "append repairs to the whole
    warm-start set" (``pad_to_budget``) to "fixed total, chosen mix"
    (``allocate_budget``); see that function for why the share is the dose that
    S3 could not vary.

    ``view`` is the training view of a repair record: ``repair_only`` (context
    up to k*, supervise a* only -- the S3 default), ``repair_suffix`` (initial
    task + short prefix + a* + the successful continuation, supervising a* and
    the suffix) or ``full`` (the whole spliced trajectory).  The suffix matters
    because the panel showed that learning a* alone does not make the student
    finish the task.

    ``action_only`` supervises only the code block of each repair segment,
    leaving the teacher's thought text unsupervised (see :func:`_action_only`).
    """
    if view not in ("repair_only", "repair_suffix", "full"):
        raise ValueError(f"view must be repair_only|repair_suffix|full, got {view!r}")
    if not repair_only and view == "repair_only":
        view = "full"  # legacy --no-repair-only callers

    from msh.config import setup_appworld_root
    from msh.sft_data import (make_repair_only, make_repair_suffix, read_jsonl,
                              write_jsonl)
    from msh.splice import to_sft_record
    from msh.trace import Trajectory
    from scripts.export_sft import _initial_messages

    setup_appworld_root()
    if split_map is None:
        from msh.sft_data import load_split_map
        split_map = load_split_map()
    usable = [r for r in repairs
              if allowed_splits is None or split_map.get(str(r.get("task_id"))) in set(allowed_splits)]
    states = select_arm_states(usable, arm, seed=seed, kappa_max=kappa_max,
                               kappa_metric=kappa_metric,
                               kappa_total_max=kappa_total_max)

    extra: list[dict] = []
    skipped = 0
    for st in states:
        try:
            tr = Trajectory.from_json(st["lr"]["spliced"])
            kappa = st["weight_kappa"]
            tr.meta["msh_kappa_per_token"] = kappa
            init = _initial_messages(tr.task_id, tr.seed, max_steps, harness=harness)
            rec = to_sft_record(tr, init, tw=tw)
            if arm == "unweighted":
                for seg in rec.get("assistant_loss", []):
                    seg.pop("weight", None)
            rec["meta"].update({"arm": arm, "msh_level": st["level"],
                                "msh_kappa_per_token": kappa,
                                "msh_kappa_total": st.get("kappa_total"),
                                "split": split_map.get(str(st["task_id"]), "unknown")})
            if view == "repair_only":
                rec = make_repair_only(rec)
            elif view == "repair_suffix":
                rec = make_repair_suffix(rec)
            if action_only:
                rec = _action_only(rec)
            if arm == "keep_help":
                k_star = rec.get("meta", {}).get("msh_k_star")
                help_text = st["lr"].get("help_text") or ""
                if k_star is not None and help_text:
                    rec = inject_help(rec, help_text, int(k_star))
            extra.append(rec)
        except Exception:
            skipped += 1
    base = read_jsonl(warmstart_path)
    if repair_share is None:
        rows, budget = pad_to_budget(base, extra, target_chars)
    else:
        rows, budget = allocate_budget(base, extra, target_chars,
                                       repair_share=repair_share, seed=seed)
    write_jsonl(rows, out_path)
    summary = {
        "arm": arm, "n_states_selected": len(states), "n_records": len(extra),
        "n_skipped_export": skipped, "tw": tw, "seed": seed, "kappa_max": kappa_max,
        "kappa_metric": kappa_metric, "kappa_total_max": kappa_total_max,
        "view": view, "action_only": action_only,
        "repair_only": view == "repair_only",
        "repair_share": repair_share,
        "levels": _level_hist(states),
        "kappa_mean": _mean([s["weight_kappa"] for s in states]),
        "kappa_total_mean": _mean([s.get("kappa_total") for s in states]),
        "budget": budget, "digest": dataset_digest(rows), "out": str(out_path),
    }
    Path(out_path).with_suffix(Path(out_path).suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def _level_hist(states: list[dict]) -> dict[str, int]:
    h: dict[str, int] = {}
    for s in states:
        h[str(s["level"])] = h.get(str(s["level"]), 0) + 1
    return dict(sorted(h.items()))


def _mean(xs: list) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def kappa_weight(kappa: float | None, tw: float) -> float:
    if kappa is None:
        return 1.0
    return math.exp(-max(float(kappa), 0.0) / max(tw, 1e-9))


def inject_help(record: dict, help_text: str, k_star: int) -> dict:
    """Keep the help message in the training context (the ``keep_help`` arm).

    The help is inserted as a user turn immediately before the decisive
    assistant action, and every later supervised segment index is shifted by
    one.  This is the "train with the cue, deploy without it" baseline that
    MSH's splice construction has to beat.
    """
    segs = list(record.get("assistant_loss", []))
    if not segs or k_star < 0 or k_star >= len(segs) or not help_text:
        return record
    aidx = segs[k_star].get("message_index")
    if aidx is None:
        return record
    out = dict(record)
    msgs = [dict(m) for m in record.get("messages", [])]
    msgs.insert(aidx, {"role": "user", "content": f"[Hint] {help_text}\n\n"})
    out["messages"] = msgs
    shifted = []
    for seg in segs:
        s2 = dict(seg)
        if int(s2.get("message_index", 0)) >= aidx:
            s2["message_index"] = int(s2["message_index"]) + 1
        shifted.append(s2)
    out["assistant_loss"] = shifted
    out["meta"] = dict(record.get("meta", {}))
    out["meta"]["help_kept_in_context"] = True
    return out
