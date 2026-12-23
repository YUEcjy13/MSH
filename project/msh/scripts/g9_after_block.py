"""G9: what does the student do after a before-action block? (0 GPU)

Four categories per blocked step, following the plan:

* ``retry_same`` -- the next action is the blocked action again;
* ``login_grounding_fail`` -- it tries to log in but the call errors
  (NameError, wrong parameter, ...);
* ``login_ok`` -- the login call executes; split further by whether the task
  eventually succeeds;
* ``unrelated`` / ``stopped`` -- anything else, or no next step.

Usage::

    python -m scripts.g9_after_block \
        --candidates runs/b2/s3/auth_phone_candidate.json \
        --rollouts runs/b2/s3/ext_accept/auth_phone_safety_v5_b_rollouts/theta0__H0__ext-auth-phone-before_action-r0__seed* \
        --out runs/b2/s3/g9_after_block.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path

from msh.harness import BeforeActionHook


def nc(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = json.load(open(a.candidates))
    items = items if isinstance(items, list) else [items]
    rules = [{"id": c["id"],
              **c["meta"]["before_action"],
              "note": c.get("text", ""),
              "max_fires": (c.get("trigger") or {}).get("max_fires", 0)}
             for c in items]

    events, first = Counter(), Counter()
    detail = []
    seen = set()
    for root in a.rollouts:
        for p in glob.glob(f"{root}/*.json"):
            if p in seen:
                continue
            seen.add(p)
            try:
                j = json.load(open(p))
            except Exception:
                continue
            if not j.get("steps"):
                continue
            h = BeforeActionHook(rules)
            hist = []
            first_cat = None
            for i, s in enumerate(j["steps"]):
                blocked = h(s.get("code", ""), "\n".join(hist))
                hist.append(f"{s.get('code','')}\n{s.get('output','')}")
                if not blocked:
                    continue
                nxt = j["steps"][i + 1] if i + 1 < len(j["steps"]) else None
                window = j["steps"][i + 1:i + 4]
                login_step = next((x for x in window
                                   if "apis.phone.login(" in (x.get("code") or "")), None)
                if nxt is None:
                    cat = "stopped"
                elif nc(nxt["code"]) == nc(s["code"]):
                    cat = "retry_same"
                elif login_step is not None:
                    err = any(m in (login_step["output"] or "")
                              for m in ("Execution failed", "Traceback", "Exception"))
                    if err:
                        cat = "login_grounding_fail"
                    else:
                        cat = "login_ok_task_ok" if j.get("success") else "login_ok_task_fail"
                elif any("show_account_passwords(" in (x.get("code") or "") for x in window):
                    # fetching credentials is a step toward login, not an
                    # unrelated action; count it separately
                    cat = "credentials_only"
                else:
                    cat = "unrelated"
                events[cat] += 1
                detail.append({"task_id": j["task_id"], "step": i, "category": cat,
                               "blocked_code": (s.get("code") or "")[:200],
                               "next_code": (nxt["code"] if nxt else "")[:200]})
                if first_cat is None:
                    first_cat = cat
            if first_cat is not None:
                first[first_cat] += 1

    payload = {"n_events": sum(events.values()), "events": dict(events),
               "first_block_per_rollout": dict(first), "detail": detail}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps({k: payload[k] for k in ("n_events", "events",
                                               "first_block_per_rollout")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
