"""Aggregate repair arms for P2 comparisons.

Each arm is a directory produced by ``scripts.repair_demo`` containing
``*.repair.json``. The same failure set should be used for every arm.

  python -m scripts.compare_repairs --arm ms h=runs/p2_msh --arm L0=runs/p2_l0 ...
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def _kappa_per_token(d: dict) -> float | None:
    level = d.get("chosen_level")
    if level is None:
        return None
    lr = next((x for x in d.get("levels", []) if x.get("level") == level), None)
    if not lr or not lr.get("kappa"):
        return None
    k = lr["kappa"]
    return k["kappa"] / max(k.get("mean_tokens", 1.0), 1.0)


def summarize(src: str) -> dict:
    rows = []
    for p in sorted(glob.glob(f"{src}/*.repair.json")):
        d = json.loads(Path(p).read_text())
        cost = d.get("cost") or {}
        teacher = (cost.get("teacher") or {}).get("completion_tokens", 0)
        rows.append({
            "task_id": d.get("task_id", Path(p).stem.replace(".repair", "")),
            "status": d.get("status"),
            "level": d.get("chosen_level"),
            "kappa_per_token": _kappa_per_token(d),
            "wall_seconds": cost.get("wall_seconds"),
            "teacher_tokens": teacher,
            "verify_ok": bool((d.get("verify") or {}).get("replay_success")),
        })
    n = len(rows)
    repaired = [r for r in rows if r["status"] == "repaired"]
    levels = [r["level"] for r in repaired if r["level"] is not None]
    kappas = [r["kappa_per_token"] for r in repaired if r["kappa_per_token"] is not None]
    return {
        "src": src,
        "n": n,
        "repaired": len(repaired),
        "repair_rate": (len(repaired) / n) if n else 0.0,
        "multi_step": sum(1 for r in rows if r["status"] == "multi_step"),
        "no_candidates": sum(1 for r in rows if r["status"] == "no_candidates"),
        "mean_level": (sum(levels) / len(levels)) if levels else None,
        "mean_kappa_per_token": (sum(kappas) / len(kappas)) if kappas else None,
        "mean_wall_seconds": (sum(r["wall_seconds"] for r in rows if r["wall_seconds"] is not None) / max(sum(1 for r in rows if r["wall_seconds"] is not None), 1)),
        "teacher_tokens": sum(r["teacher_tokens"] for r in rows),
        "verify_ok": sum(1 for r in repaired if r["verify_ok"]),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=directory")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    arms = {}
    for spec in a.arm:
        name, _, src = spec.partition("=")
        if not src:
            raise SystemExit(f"bad --arm {spec!r}; use name=dir")
        arms[name] = summarize(src)

    print("| arm | n | repaired | rate | multi | mean L | mean kappa/tok | wall s | teacher tok |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, m in arms.items():
        lvl = "" if m["mean_level"] is None else f"{m['mean_level']:.2f}"
        kap = "" if m["mean_kappa_per_token"] is None else f"{m['mean_kappa_per_token']:.3f}"
        wall = "" if m["mean_wall_seconds"] is None else f"{m['mean_wall_seconds']:.1f}"
        print(f"| {name} | {m['n']} | {m['repaired']} | {m['repair_rate']:.2f} | {m['multi_step']} | "
              f"{lvl} | {kap} | {wall} | {m['teacher_tokens']} |")
    if a.out:
        Path(a.out).write_text(json.dumps(arms, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
