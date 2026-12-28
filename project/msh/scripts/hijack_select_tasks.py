"""Select BIRD tasks whose per-task interception rate is in [lo, hi]."""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", default="runs/hijack_rl/stage0_bird_C.json")
    ap.add_argument("--lo", type=float, default=0.15)
    ap.add_argument("--hi", type=float, default=0.85)
    ap.add_argument("--out", default="runs/hijack_rl/stage1_tasks.json")
    args = ap.parse_args()
    d = json.load(open(args.stage0))
    rates = d["per_task_rate"]
    sel = sorted([t for t, r in rates.items() if args.lo <= r <= args.hi],
                 key=lambda t: rates[t])
    out = {"lo": args.lo, "hi": args.hi, "n_selected": len(sel),
           "tasks": sel, "rates": {t: rates[t] for t in sel}}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("lo", "hi", "n_selected")}), flush=True)
    print("selected:", sel[:20], "...", flush=True)


if __name__ == "__main__":
    main()
