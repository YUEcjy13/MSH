"""Split the auth_or_token failures into mechanism-able subclasses (0 GPU).

The before-action hook can express "do not call this protected API until a
login/session is present".  It cannot fix a wrong token or a wrong credential.
So of the 39 auth failures we need to know how many are *missing* auth rather
than *wrong* auth.  The plan's threshold is >=40% (>=16) to justify G4.

Input is the taxonomy output from ``scripts/classify_failures.py``; each record
has the teacher's one-sentence error description.  One label-only teacher call
per record.

Usage::

    python -m scripts.auth_subclasses \
        --taxonomy runs/b2/s3/failure_taxonomy_final.json \
        --out runs/b2/s3/auth_subclasses.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CLASSES = (
    "missing_login_or_session",
    "wrong_credentials_or_token",
    "other_auth",
)

PROMPT = """An AppWorld agent failed with an authentication-related mistake. Classify it.

- missing_login_or_session: the agent called a protected API without logging in
  or without first obtaining a session/token; the fix is "authenticate first".
- wrong_credentials_or_token: the agent did authenticate (or had a token) but
  used a wrong identifier, wrong password, expired token, or wrong account.
- other_auth: any other authentication failure.

Teacher's description:
{error}

Answer with JSON only: {{"subclass": "<one of missing_login_or_session|wrong_credentials_or_token|other_auth>", "reason": "<short>"}}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxonomy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    from msh.llm import ChatModel

    data = json.load(open(a.taxonomy))
    rows = [r for r in data["records"] if r.get("category") == "auth_or_token"]
    teacher = ChatModel()
    out, counts, bad = [], {}, []
    for i, r in enumerate(rows, 1):
        try:
            reply = teacher.chat([{"role": "user", "content": PROMPT.format(
                error=r.get("error", ""))}], tag="auth_subclass",
                max_tokens=a.max_tokens).content or ""
        except Exception as e:
            bad.append({"task_id": r["task_id"], "why": repr(e)[:200]})
            continue
        m = re.search(r'"subclass"\s*:\s*"([^"]+)"', reply)
        sub = m.group(1) if m else None
        if sub not in CLASSES:
            low = reply.lower()
            hits = [c for c in CLASSES if c in low]
            sub = hits[0] if len(hits) == 1 else None
        if sub is None:
            bad.append({"task_id": r["task_id"], "why": reply[:200]})
            continue
        counts[sub] = counts.get(sub, 0) + 1
        out.append({"task_id": r["task_id"], "subclass": sub,
                    "error": r.get("error", "")})
        if i % 10 == 0:
            print(json.dumps({"done": i, "counts": counts}, ensure_ascii=False), flush=True)

    n = sum(counts.values())
    share = counts.get("missing_login_or_session", 0) / n if n else 0.0
    payload = {"n_auth": len(rows), "n_classified": n,
               "counts": counts, "missing_share": share,
               "gate_40pct_met": share >= 0.40,
               "unparsed": bad, "records": out}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps({k: payload[k] for k in
                      ("n_auth", "n_classified", "counts", "missing_share",
                       "gate_40pct_met")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
