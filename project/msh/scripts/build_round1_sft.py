"""Build a clean round-1 SFT mix from repaired trajectories.

Only verifier-clean repaired records are used; warm-start successes are added
as the base.  Same-cluster component text is removed when a harness is given.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from msh.sft_data import (load_split_map, read_jsonl, select_clean_repairs, write_jsonl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repairs", action="append", required=True,
                    help="directory containing *.repair.json; repeatable")
    ap.add_argument("--warmstart", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--harness-json", default="")
    ap.add_argument("--tw", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--allow-replay-mismatch", action="store_true")
    ap.add_argument("--repair-only", action="store_true",
                    help="supervise only the decisive repair action; keep legal prefix as context")
    ap.add_argument("--repair-suffix", action="store_true",
                    help="keep a short prefix, the decisive action, and the successful suffix")
    ap.add_argument("--splits", default="train",
                    help="comma-separated allowed splits; official SFT must be train")
    a = ap.parse_args()

    raw = []
    for d in a.repairs:
        for p in sorted(glob.glob(f"{d}/*.repair.json")):
            try:
                raw.append(json.loads(Path(p).read_text()))
            except Exception:
                pass
    split_map = load_split_map()
    allowed = {x.strip() for x in a.splits.split(",") if x.strip()}
    clean, stats = select_clean_repairs(raw, require_replay_clean=not a.allow_replay_mismatch,
                                       split_map=split_map, allowed_splits=allowed)
    from msh.harness import DeploymentHarness
    harness = DeploymentHarness.load(a.harness_json) if a.harness_json else None
    cluster_by_task = {str(d.get("task_id")): str(d.get("category") or "unlocated") for d in clean}
    # build_round_data expects repair dicts and calls the existing exporter;
    # write a temporary repair directory is unnecessary because we pass the
    # already-filtered list through the lower-level exporter.
    from msh.sft_data import export_repair_records, mix_records
    extra, exp_stats = export_repair_records(clean, harness, cluster_by_task,
                                             tw=a.tw, max_steps=a.max_steps)
    if a.repair_only:
        from msh.sft_data import make_repair_only
        extra = [make_repair_only(r) for r in extra]
    elif a.repair_suffix:
        from msh.sft_data import make_repair_suffix
        extra = [make_repair_suffix(r) for r in extra]
    base = read_jsonl(a.warmstart)
    rows = mix_records(base, extra, repeat=a.repeat)
    write_jsonl(rows, a.out)
    summary = {"repairs": a.repairs, "warmstart": a.warmstart, "out": a.out,
               "selection": stats, "export": exp_stats, "base": len(base),
               "extra": len(extra), "total": len(rows), "repeat": a.repeat}
    Path(a.out).with_suffix(Path(a.out).suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
