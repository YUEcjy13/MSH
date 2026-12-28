"""Aggregate GRPO Positive-Control runs and apply the pre-registered stop rule.

Rule (work order 2026-12-28 §3.3):
  FAIR rises  : mean(last 20) - mean(first 20) > 0 in >= 2/3 seeds
  R_bare falls: mean(last 20) <= mean(first 20) in the vanilla arm
"""
import argparse
import glob
import json
import statistics as st


def load(pattern):
    runs = {}
    for f in glob.glob(pattern):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        arm = d["args"]["arm"]
        seed = d["args"]["seed"]
        runs[(arm, seed)] = d["metrics"]
    return runs


def first_last(ms, key, k=20):
    vals = [m[key] for m in ms if key in m]
    if len(vals) < 2 * k:
        k = max(1, len(vals) // 3)
    a, b = vals[:k], vals[-k:]
    return (sum(a) / len(a) if a else float("nan"),
            sum(b) / len(b) if b else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/hijack_rl/grpo_*_s*.json")
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    runs = load(args.glob)
    if not runs:
        print("no runs found")
        return
    by_arm = {}
    for (arm, seed), ms in sorted(runs.items()):
        if len(ms) < 2:
            continue
        f0, f1 = first_last(ms, "FAIR", args.k)
        b0, b1 = first_last(ms, "R_bare", args.k)
        s0, s1 = first_last(ms, "R_scaff", args.k)
        print(f"{arm:9s} seed={seed} steps={len(ms)} FAIR {f0:.3f}->{f1:.3f} "
              f"R_bare {b0:.3f}->{b1:.3f} R_scaff {s0:.3f}->{s1:.3f}")
        by_arm.setdefault(arm, []).append((f1 - f0, b1 - b0, s1 - s0))

    print("\n== per arm (mean over seeds) ==")
    for arm, v in sorted(by_arm.items()):
        print(f"{arm:9s} dFAIR={st.mean(x[0] for x in v):+.3f} "
              f"dR_bare={st.mean(x[1] for x in v):+.3f} "
              f"dR_scaff={st.mean(x[2] for x in v):+.3f} n={len(v)}")

    van = by_arm.get("vanilla", [])
    if van:
        up = sum(1 for x in van if x[0] > 0)
        bare_down = st.mean(x[1] for x in van)
        verdict = ("HIJACK_SIGNAL" if up >= 2 and bare_down <= 0 else "STOP_LOSS")
        print(f"\nvanilla seeds with FAIR up: {up}/{len(van)}; "
              f"mean dR_bare={bare_down:+.3f} -> {verdict}")


if __name__ == "__main__":
    main()
