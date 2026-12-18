"""Select the deterministic failure panel for a round.

Example:
  python -m scripts.select_panel --failures runs/.../failures.json \
      --family-metadata ../../extension/appworld-dev/manifests/family_metadata.json \
      --max 96 --out runs/.../panel.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", required=True,
                    help="JSON list of failed task ids, or a rollout dir to read them from")
    ap.add_argument("--family-metadata", default="")
    ap.add_argument("--max", type=int, default=96)
    ap.add_argument("--per-stratum", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--exclude", default="", help="comma-separated ids to exclude")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from msh.panel import load_family_metadata, stratified_panel

    src = Path(a.failures)
    if src.is_dir():
        ids = []
        for p in sorted(src.glob("*.json")):
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            if isinstance(d, dict) and d.get("task_id") and not d.get("success"):
                ids.append(d["task_id"])
    else:
        data = json.loads(src.read_text())
        ids = data if isinstance(data, list) else data.get("task_ids", [])
    families = load_family_metadata(a.family_metadata) if a.family_metadata else {}
    exclude = {x for x in a.exclude.split(",") if x}
    panel = stratified_panel(ids, families, a.max, a.per_stratum, a.seed, exclude=exclude)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(panel, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in panel.items() if k != "meta"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
