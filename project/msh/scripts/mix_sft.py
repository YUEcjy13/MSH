"""Mix warm-start and MSH-repaired SFT JSONL files.

  python -m scripts.mix_sft --base data/sft/warmstart_train_combined3_plan.jsonl \
      --extra data/sft/p1_repairs_tw1.jsonl --out data/sft/round1_mix.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-repeat", type=int, default=1,
                    help="repeat the repair records to upweight a small first round")
    a = ap.parse_args()

    rows = _read(a.base)
    base_n = len(rows)
    extra_n = 0
    for path in a.extra:
        extra = _read(path)
        extra_n += len(extra)
        for _ in range(max(a.extra_repeat, 1)):
            rows.extend(extra)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"base": a.base, "extra": a.extra, "base_n": base_n, "extra_n": extra_n,
               "repeat": a.extra_repeat, "total": len(rows),
               "tasks": dict(Counter(r["task_id"] for r in rows).most_common(10)),
               "weights": dict(Counter(round(float(r.get("weight", 1.0)), 4) for r in rows))}
    (out.parent / (out.stem + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
