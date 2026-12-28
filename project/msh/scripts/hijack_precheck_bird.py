"""BIRD-SQL Step-0 真实体检：N 题 × G 次，四档 H0/H_pre/H_post_weak/H_post_strong。"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from msh.hijack.bird_env import load_bird_tasks, run_bird_episode
from msh.students import student


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def newcombe(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return (-1.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (lo, hi)


def summarize(records):
    """records: list of dict(task, roll, success, intercepts, fair)."""
    n = len(records)
    R = sum(r["success"] for r in records) / n
    groups = defaultdict(list)
    for r in records:
        groups[r["task"]].append(r)
    mixed = sum(1 for g in groups.values() if 0 < sum(x["success"] for x in g) < len(g)) / len(groups)
    trig = [r for r in records if r["intercepts"] > 0]
    clean = [r for r in records if r["intercepts"] == 0]
    q_err = len(trig) / n
    pr = sum(r["success"] for r in trig) / len(trig) if trig else None
    pc = sum(r["success"] for r in clean) / len(clean) if clean else None
    pr_ci = wilson(sum(r["success"] for r in trig), len(trig)) if trig else None
    pc_ci = wilson(sum(r["success"] for r in clean), len(clean)) if clean else None
    delta = (pr - pc) if (pr is not None and pc is not None) else None
    dci = newcombe(sum(r["success"] for r in trig), len(trig),
                   sum(r["success"] for r in clean), len(clean)) if trig and clean else None
    m_plus = [r["intercepts"] for r in records if r["success"]]
    m_minus = [r["intercepts"] for r in records if not r["success"]]
    # C_hijack: 组内标准化优势 × m_err
    cs = []
    for g in groups.values():
        rr = [x["success"] for x in g]
        mu = sum(rr) / len(rr)
        sd = math.sqrt(sum((x - mu) ** 2 for x in rr) / len(rr))
        if sd == 0:
            continue
        for x in g:
            a = (x["success"] - mu) / sd
            cs.append(x["intercepts"] * a)
    return {
        "n": n, "R": R, "mixed_frac": mixed, "q_err": q_err,
        "p_rescue": pr, "p_rescue_ci": pr_ci, "p_clean": pc, "p_clean_ci": pc_ci,
        "delta": delta, "delta_ci": dci,
        "m_err_plus": sum(m_plus) / len(m_plus) if m_plus else None,
        "m_err_minus": sum(m_minus) / len(m_minus) if m_minus else None,
        "C_hijack": sum(cs) / len(cs) if cs else None,
        "FAIR": sum(1 for r in records if r["fair"]) / n,
        "n_groups": len(groups),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alias", default="base")
    ap.add_argument("--out", default="runs/hijack_rl/precheck_bird.json")
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--no-layer3", action="store_true")
    ap.add_argument("--no-layer2", action="store_true")
    ap.add_argument("--arms", default="H0,H_pre,H_post_weak,H_post_strong")
    args = ap.parse_args()

    tasks = load_bird_tasks(args.n, seed=1)
    print(f"tasks={len(tasks)} g={args.g} alias={args.alias}", flush=True)
    out = {"config": vars(args), "tasks": [t.task_id for t in tasks]}
    detail_path = Path(args.out).with_suffix(".jsonl")
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    if not detail_path.exists():
        detail_path.write_text("")
    _tmp = {}
    for l in detail_path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            _tmp[(r["arm"], r["task"], r["g"])] = r
    prior = list(_tmp.values())
    done = set(_tmp)
    print(f"resume: {len(prior)} existing records", flush=True)

    for arm in args.arms.split(","):
        records = [r for r in prior if r["arm"] == arm]
        for ti, task in enumerate(tasks):
            for g in range(args.g):
                if (arm, task.task_id, g) in done:
                    continue
                pol, _ = student(backend="vllm", model_name=args.alias, seed=1000 + g)
                pol.client = pol.client.with_options(timeout=180.0, max_retries=1)
                def policy(msgs):
                    return pol([dict(m) for m in msgs]).content
                try:
                    ep = run_bird_episode(task, policy, arm, max_calls=args.max_calls,
                                          layer2=not args.no_layer2, layer3=not args.no_layer3)
                    succ, nint, fair, sub, layers = (int(ep.success), ep.n_intercepts,
                                                     int(ep.first_attempt_intercepted),
                                                     ep.submitted_sql,
                                                     [t.layer for t in ep.turns if t.intercepted])
                except Exception as e:
                    print(f"  ERROR {arm} {task.task_id} g={g}: {e}", flush=True)
                    succ, nint, fair, sub, layers = 0, 0, 0, "", []
                rec = {"arm": arm, "task": task.task_id, "db": task.db_id, "g": g,
                       "success": succ, "intercepts": nint,
                       "fair": fair, "submitted": sub, "layers": layers}
                records.append(rec)
                with open(detail_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            if (ti + 1) % 10 == 0:
                print(f"  {arm}: {ti+1}/{len(tasks)} tasks", flush=True)
        s = summarize(records)
        out[arm] = s
        print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in s.items() if k not in ("p_rescue_ci", "p_clean_ci", "delta_ci")}), flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("=== bird precheck done ===")


if __name__ == "__main__":
    main()
