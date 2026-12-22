"""Offline specificity audit for before-action components (0 GPU).

The existing trigger audit looks at *observations* (error patterns).  A
before-action rule is triggered by the *proposed code*, so it needs its own
audit: simulate the rule over every step of successful and failed trajectories
and count how often it would block.

A rule passes when it would fire on at most 10% of successful trajectories
(false positives) and the failure/success lift is at least 2 -- the same
criterion as the observation-side trigger audit.

Usage::

    python -m scripts.audit_before_action \
        --candidates runs/b2/s3/auth_candidates.json \
        --rollouts runs/b2/warmstart_rollout_s100 \
        --out runs/b2/s3/auth_trigger_audit.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

from msh.harness import BeforeActionHook


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--as-json", action="store_true",
                    help="candidates file is a list of ComponentCandidate dicts")
    a = ap.parse_args()

    data = json.loads(Path(a.candidates).read_text())
    items = data if isinstance(data, list) else [data]
    rules = []
    for c in items:
        check = (c.get("meta") or {}).get("before_action") or {}
        if not check:
            continue
        rules.append({"id": c["id"], "block_pattern": check.get("block_pattern", ""),
                      "require_present": check.get("require_present", ""),
                      "require_absent": check.get("require_absent", ""),
                      "note": c.get("text", ""),
                      "max_fires": (c.get("trigger") or {}).get("max_fires", 0)})

    succ, fail = [], []
    seen = set()
    for root in a.rollouts:
        for p in sorted(glob.glob(f"{root}/**/*.json", recursive=True)):
            if p in seen:
                continue
            seen.add(p)
            try:
                j = json.load(open(p))
            except Exception:
                continue
            if not j.get("steps"):
                continue
            (succ if j.get("success") is True else fail).append(j)

    out = {"n_success": len(succ), "n_fail": len(fail), "components": {}}
    for r in rules:
        s_fire = f_fire = 0
        for trajs, is_succ in ((succ, True), (fail, False)):
            for j in trajs:
                # max_fires is per episode, so the hook must be fresh per
                # trajectory; a shared hook exhausts its budget after the first
                # few fires and then counts nothing.
                h = BeforeActionHook([r])
                fired = False
                hist = []
                for s in j["steps"]:
                    if h(s.get("code", ""), "\n".join(hist)):
                        fired = True
                    hist.append(f"{s.get('code','')}\n{s.get('output','')}")
                if fired:
                    if is_succ:
                        s_fire += 1
                    else:
                        f_fire += 1
        sr = s_fire / max(len(succ), 1)
        fr = f_fire / max(len(fail), 1)
        lift = fr / sr if sr > 1e-9 else float("inf")
        ok = sr <= 0.10 and lift >= 2.0
        out["components"][r["id"]] = {
            "success_fire": s_fire, "success_rate": sr,
            "fail_fire": f_fire, "fail_rate": fr, "lift": lift, "ok": ok}
        print(json.dumps({r["id"]: out["components"][r["id"]]}, ensure_ascii=False))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"n_success": len(succ), "n_fail": len(fail),
                      "n_rules": len(rules)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
