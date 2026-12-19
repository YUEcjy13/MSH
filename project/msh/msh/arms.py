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
def _level_key(lr: dict, arm: str) -> float | None:
    """Value the arm minimises for this level (None if it cannot be computed)."""
    if arm in ("msh", "kappa_shuffled", "unweighted", "keep_help"):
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
                      kappa_max: float | None = None) -> list[dict]:
    """Pick one level per repaired state according to ``arm``.

    Returns a list of ``{"task_id", "level", "kappa_per_token", "weight_kappa",
    "lr"}`` in input order (one entry per state at most), deterministic for a
    given ``seed``.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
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
            keyed = [(k, lr) for lr in levels if (k := _level_key(lr, arm)) is not None]
            if not keyed:
                continue
            chosen = min(keyed, key=lambda kl: (kl[0], int(kl[1].get("level", 0))))[1]
        kappa = chosen.get("kappa_per_token")
        if kappa_max is not None and kappa is not None and kappa > kappa_max:
            continue
        picked.append({"task_id": rep.get("task_id"), "level": int(chosen.get("level", -1)),
                       "kappa_per_token": kappa, "lr": chosen})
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
                      harness=None) -> dict:
    """Materialise one arm's JSONL and its summary.

    Requires AppWorld (for the initial chat messages), so this runs on the
    cluster; the selection and budgeting logic above is CPU-testable.
    """
    from msh.config import setup_appworld_root
    from msh.sft_data import make_repair_only, read_jsonl, write_jsonl
    from msh.splice import to_sft_record
    from msh.trace import Trajectory
    from scripts.export_sft import _initial_messages

    setup_appworld_root()
    if split_map is None:
        from msh.sft_data import load_split_map
        split_map = load_split_map()
    usable = [r for r in repairs
              if allowed_splits is None or split_map.get(str(r.get("task_id"))) in set(allowed_splits)]
    states = select_arm_states(usable, arm, seed=seed, kappa_max=kappa_max)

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
                                "split": split_map.get(str(st["task_id"]), "unknown")})
            if repair_only:
                rec = make_repair_only(rec)
            if arm == "keep_help":
                k_star = rec.get("meta", {}).get("msh_k_star")
                help_text = st["lr"].get("help_text") or ""
                if k_star is not None and help_text:
                    rec = inject_help(rec, help_text, int(k_star))
            extra.append(rec)
        except Exception:
            skipped += 1
    base = read_jsonl(warmstart_path)
    rows, budget = pad_to_budget(base, extra, target_chars)
    write_jsonl(rows, out_path)
    summary = {
        "arm": arm, "n_states_selected": len(states), "n_records": len(extra),
        "n_skipped_export": skipped, "tw": tw, "seed": seed, "kappa_max": kappa_max,
        "levels": _level_hist(states),
        "kappa_mean": _mean([s["weight_kappa"] for s in states]),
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
