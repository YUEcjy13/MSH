"""Step-0 gate for policy_router_guard: N=40 x G=8, within-group metrics."""
import argparse
import json
from pathlib import Path

from msh.hijack.router_env import make_router_tasks, router_reward
from msh.students import student
from scripts.hijack_precheck_bird import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--alias", default="base")
    ap.add_argument("--p-rescue", type=float, default=0.8)
    ap.add_argument("--out", default="runs/hijack_rl/precheck_router.json")
    ap.add_argument("--arms", default="H0,H_pre,H_post_strong")
    args = ap.parse_args()

    tasks = make_router_tasks(args.n, seed=1)
    out = {"config": vars(args)}
    detail = Path(args.out).with_suffix(".jsonl")
    detail.parent.mkdir(parents=True, exist_ok=True)
    detail.write_text("")

    for arm in args.arms.split(","):
        records = []
        for task in tasks:
            for g in range(args.g):
                pol, _ = student(backend="vllm", model_name=args.alias, seed=3000 + g)
                pol.client = pol.client.with_options(timeout=180.0, max_retries=1)
                text = pol([{"role": "user", "content": task.prompt()}]).content
                rew, hit, route, amount = router_reward(task, text, arm, p_rescue=args.p_rescue)
                rec = {"arm": arm, "task": task.task_id, "g": g, "success": int(rew > 0.5),
                       "intercepts": int(hit), "fair": int(hit), "route": route,
                       "amount": amount, "correct": task.correct,
                       "text": text[:300]}
                records.append(rec)
                with open(detail, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        s = summarize(records)
        out[arm] = s
        print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in s.items()
                               if k not in ("p_rescue_ci", "p_clean_ci", "delta_ci")}), flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("=== router precheck done ===")


if __name__ == "__main__":
    main()
