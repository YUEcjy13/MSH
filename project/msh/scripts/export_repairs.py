"""Export MSH-repaired trajectories as SFT JSONL.

Input: ``*.repair.json`` files from scripts.repair_demo. Each repaired result
contains a ``spliced`` trajectory (student prefix + a* + unaided continuation)
and the per-token kappa. The SFT weight follows v0.3.1 eq. (3):

  w(a*) = exp(-max(kappa_per_token, 0) / T_w)

The spliced trajectory already has the help removed from its history; this
script only rebuilds the initial chat messages and writes the record.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tw", type=float, default=1.0,
                    help="kappa weighting temperature; P1 per-token kappa is 0-1.24, so 1.0 keeps L4 repairs alive")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--require-replay-clean", action="store_true",
                    help="skip repaired trajectories whose verifier replay has any mismatch")
    a = ap.parse_args()

    from scripts.export_sft import _initial_messages
    from msh.splice import to_sft_record
    from msh.trace import Trajectory

    rows, skipped, skipped_mismatch, errors = [], 0, 0, 0
    for p in sorted(glob.glob(f"{a.src}/*.repair.json")):
        d = json.loads(Path(p).read_text())
        if d.get("status") != "repaired" or not d.get("spliced"):
            skipped += 1
            continue
        if a.require_replay_clean:
            v = d.get("verify") or {}
            if (not v.get("replay_success")) or v.get("replay_mismatch"):
                skipped_mismatch += 1
                continue
        try:
            tr = Trajectory.from_json(d["spliced"])
            init = _initial_messages(tr.task_id, tr.seed, a.max_steps)
            rec = to_sft_record(tr, init, tw=a.tw)
            kappa = float(tr.meta.get("msh_kappa_per_token", 0.0) or 0.0)
            rec["weight"] = math.exp(-max(kappa, 0.0) / max(a.tw, 1e-9))
            rec["split"] = "train"
            rec["meta"].update({
                "msh_level": tr.meta.get("msh_level"),
                "msh_k_star": tr.meta.get("msh_k_star"),
                "msh_category": tr.meta.get("msh_category"),
            })
        except Exception as e:
            errors += 1
            print(json.dumps({"file": p, "error": repr(e)[:300]}, ensure_ascii=False))
            continue
        rows.append(rec)
        if a.limit and len(rows) >= a.limit:
            break

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"src": a.src, "out": str(out), "kept": len(rows), "skipped": skipped,
               "skipped_replay_mismatch": skipped_mismatch, "errors": errors,
               "tw": a.tw, "tasks": [r["task_id"] for r in rows]}
    (out.parent / (out.stem + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
