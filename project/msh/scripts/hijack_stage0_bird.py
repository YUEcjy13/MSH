"""Stage 0 pilot: per-task interception-rate distribution and unit cost.

Runs one harness configuration (A / B / C / ADiag) on N BIRD tasks x G rollouts
and writes a configuration-tagged detail file.  Each config MUST use its own
--out so the (arm, task, g) resume key cannot mix configurations.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from msh.hijack.bird_env import load_bird_tasks, run_bird_episode
from msh.students import student
from scripts.hijack_precheck_bird import summarize

CONFIGS = {
    # layer2, layer3, diagnose
    "A": (False, False, False),
    "B": (True, False, False),
    "C": (True, True, False),
    "ADiag": (False, False, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--g", type=int, default=2)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--alias", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-calls", type=int, default=6)
    args = ap.parse_args()

    layer2, layer3, diag = CONFIGS[args.config]
    if diag:
        raise SystemExit("ADiag needs the frozen 14B diagnoser; run scripts.hijack_stage0_diag")

    tasks = load_bird_tasks(args.n, seed=1)
    out_path = Path(args.out)
    detail = out_path.with_suffix(".jsonl")
    detail.parent.mkdir(parents=True, exist_ok=True)
    prior = {}
    if detail.exists():
        for l in detail.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                prior[(r["task"], r["g"])] = r
    print(f"config={args.config} tasks={len(tasks)} g={args.g} resume={len(prior)}", flush=True)

    t0 = time.time()
    records = list(prior.values())
    for ti, task in enumerate(tasks):
        for g in range(args.g):
            if (task.task_id, g) in prior:
                continue
            pol, _ = student(backend="vllm", model_name=args.alias, seed=4000 + g)
            pol.client = pol.client.with_options(timeout=180.0, max_retries=1)

            def policy(msgs):
                return pol([dict(m) for m in msgs]).content

            try:
                ep = run_bird_episode(task, policy, "H_post_strong", max_calls=args.max_calls,
                                      layer2=layer2, layer3=layer3)
                succ, nint = int(ep.success), ep.n_intercepts
                fair, layers = int(ep.first_attempt_intercepted), [t.layer for t in ep.turns if t.intercepted]
            except Exception as e:
                print(f"ERROR {task.task_id} g={g}: {e}", flush=True)
                succ, nint, fair, layers = 0, 0, 0, []
            rec = {"arm": args.config, "config": args.config, "layer2": layer2,
                   "layer3": layer3, "diag": diag, "task": task.task_id,
                   "db": task.db_id, "g": g, "success": succ,
                   "intercepts": nint, "fair": fair, "layers": layers}
            records.append(rec)
            with open(detail, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if (ti + 1) % 20 == 0:
            el = time.time() - t0
            done = len(records)
            print(f"  {ti+1}/{len(tasks)} tasks, {done} rollouts, {el:.0f}s, "
                  f"{done/max(el,1e-9)*3600:.1f} rollouts/GPU-h", flush=True)

    elapsed = time.time() - t0
    per_task = defaultdict(list)
    for r in records:
        per_task[r["task"]].append(1 if r["intercepts"] > 0 else 0)
    rates = {t: sum(v) / len(v) for t, v in per_task.items()}
    hist = Counter()
    for r in rates.values():
        b = min(10, int(r * 10 + 1e-9))
        hist[f"{b/10:.1f}-{(b+1)/10:.1f}"] += 1

    result = {
        "config": args.config, "n": args.n, "g": args.g,
        "rollouts": len(records), "elapsed_s": elapsed,
        "rollouts_per_gpu_h": (len(records) / elapsed * 3600 if elapsed else None),
        "n_selected_015_085": sum(1 for r in rates.values() if 0.15 <= r <= 0.85),
        "task_intercept_hist": dict(sorted(hist.items())),
        "within": summarize(records),
        "per_task_rate": rates,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_task_rate"}, ensure_ascii=False)[:2000], flush=True)
    print("=== stage0 done ===")


if __name__ == "__main__":
    main()
