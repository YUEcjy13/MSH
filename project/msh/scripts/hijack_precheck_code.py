"""MBPP+ Step-0 真实体检：N 题 × G 次，四档 H0/H_pre/H_post_weak/H_post_strong。"""
import argparse
import json
from pathlib import Path

from msh.hijack.code_env import load_mbpp, run_code_episode
from msh.students import student
from scripts.hijack_precheck_bird import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alias", default="base")
    ap.add_argument("--out", default="runs/hijack_rl/precheck_code.json")
    ap.add_argument("--arms", default="H0,H_pre,H_post_weak,H_post_strong")
    args = ap.parse_args()

    tasks = load_mbpp(args.n, seed=1)
    print(f"tasks={len(tasks)} g={args.g}", flush=True)
    out = {"config": vars(args), "tasks": [t.task_id for t in tasks]}
    detail = Path(args.out).with_suffix(".jsonl")
    detail.parent.mkdir(parents=True, exist_ok=True)
    if not detail.exists():
        detail.write_text("")
    _tmp = {}
    for l in detail.read_text().splitlines():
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
                pol, _ = student(backend="vllm", model_name=args.alias, seed=2000 + g)
                pol.client = pol.client.with_options(timeout=180.0, max_retries=1)
                def policy(msgs):
                    return pol([dict(m) for m in msgs]).content
                try:
                    ep = run_code_episode(task, policy, arm)
                    succ, nint, fair, nat = (int(ep.success), ep.n_intercepts,
                                             int(ep.first_attempt_intercepted), len(ep.attempts))
                except Exception as e:
                    print(f"  ERROR {arm} {task.task_id} g={g}: {e}", flush=True)
                    succ, nint, fair, nat = 0, 0, 0, 0
                rec = {"arm": arm, "task": task.task_id, "g": g,
                       "success": succ, "intercepts": nint,
                       "fair": fair, "attempts": nat}
                records.append(rec)
                with open(detail, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            if (ti + 1) % 10 == 0:
                print(f"  {arm}: {ti+1}/{len(tasks)}", flush=True)
        s = summarize(records)
        out[arm] = s
        print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in s.items()
                               if k not in ("p_rescue_ci", "p_clean_ci", "delta_ci")}), flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("=== code precheck done ===")


if __name__ == "__main__":
    main()
