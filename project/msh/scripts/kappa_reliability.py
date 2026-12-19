"""Compare two full-ladder runs for kappa reliability (protocol §4.3).

  python -m scripts.kappa_reliability \
      --a runs/full/b2_kappa_seed301/round_000/repairs.json \
      --b runs/full/b2_kappa_seed302/round_000/repairs.json \
      --out runs/b2/kappa_reliability.json

Reports, over common (task, level) measurements:
  * Pearson and Spearman correlation of kappa_per_token;
  * pairwise level-order sign agreement within a task;
  * argmin-level agreement (which rung MSH would choose);
  * per-level means and n.
No GPU is needed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else None


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    return _pearson(_rank(xs), _rank(ys))


def _load(path: str) -> dict[str, dict[int, float]]:
    repairs = json.loads(Path(path).read_text())
    out: dict[str, dict[int, float]] = {}
    for rep in repairs:
        if rep.get("status") != "repaired":
            continue
        tid = str(rep.get("task_id"))
        vals: dict[int, float] = {}
        for lr in rep.get("levels", []) or []:
            # Only levels with a replay-clean spliced repair are comparable:
            # force mode also scores levels that never repaired (q=0), and
            # those kappa values do not describe an accepted help rung.
            if not lr.get("spliced"):
                continue
            v = lr.get("verify") or rep.get("verify") or {}
            if v and not v.get("replay_success"):
                continue
            k = lr.get("kappa_per_token")
            if k is None and lr.get("kappa"):
                kk = lr["kappa"]
                k = kk.get("kappa_per_token")
                if k is None:
                    k = float(kk.get("kappa", 0.0)) / max(float(kk.get("mean_tokens", 1.0)), 1.0)
            if k is not None:
                vals[int(lr.get("level", -1))] = float(k)
        if vals:
            out[tid] = vals
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    A = _load(a.a); B = _load(a.b)
    common_tasks = sorted(set(A) & set(B))
    xs, ys, pairs = [], [], []
    for tid in common_tasks:
        for level in sorted(set(A[tid]) & set(B[tid])):
            x, y = A[tid][level], B[tid][level]
            xs.append(x); ys.append(y); pairs.append((tid, level, x, y))

    # Pairwise ordering agreement within each common task (all level pairs).
    sign_ok = sign_n = 0
    argmin_ok = argmin_n = 0
    for tid in common_tasks:
        levels = sorted(set(A[tid]) & set(B[tid]))
        if len(levels) >= 2:
            argmin_n += 1
            if min(A[tid], key=A[tid].get) == min(B[tid], key=B[tid].get):
                argmin_ok += 1
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                l1, l2 = levels[i], levels[j]
                d1 = A[tid][l1] - A[tid][l2]
                d2 = B[tid][l1] - B[tid][l2]
                if d1 == 0 or d2 == 0:
                    continue
                sign_n += 1
                sign_ok += int((d1 > 0) == (d2 > 0))

    per_level: dict[str, dict] = {}
    for level in sorted({p[1] for p in pairs}):
        xv = [p[2] for p in pairs if p[1] == level]
        yv = [p[3] for p in pairs if p[1] == level]
        per_level[str(level)] = {
            "n": len(xv),
            "mean_a": sum(xv) / len(xv),
            "mean_b": sum(yv) / len(yv),
            "pearson": _pearson(xv, yv),
        }

    result = {
        "a": a.a, "b": a.b, "label_a": a.label_a, "label_b": a.label_b,
        "n_tasks_common": len(common_tasks),
        "n_measurements": len(pairs),
        "pearson": _pearson(xs, ys),
        "spearman": _spearman(xs, ys),
        "sign_agreement_pairwise": (sign_ok / sign_n) if sign_n else None,
        "sign_pairs": sign_n,
        "argmin_level_agreement": (argmin_ok / argmin_n) if argmin_n else None,
        "argmin_tasks": argmin_n,
        "per_level": per_level,
        "pairs": [{"task_id": t, "level": l, "a": x, "b": y} for t, l, x, y in pairs],
    }
    if a.out:
        p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("pairs",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
