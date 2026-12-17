"""Compare routing rules on one repair profile (P3 smoke).

  python -m scripts.route_compare --src runs/p1_repair_5 --kappa-max 0.5
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from msh.profile import HelpProfile
from msh.routing import route_all_externalize, route_all_internalize, route_ours, route_random


def load(src: str) -> HelpProfile:
    p = HelpProfile()
    for f in sorted(glob.glob(f"{src}/*.repair.json")):
        p.add(json.loads(Path(f).read_text()))
    p.end_round()
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--kappa-max", type=float, default=0.5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    p0 = load(a.src)
    rows = []
    for c in p0.clusters.values():
        rows.append({"cluster": c.cluster, "n": c.n_states, "rep": c.n_repaired,
                     "kappa_bar": c.kappa_bar, "levels": dict(c.level_hist())})
    rules = {
        "all_internalize": route_all_internalize(load(a.src)),
        "all_externalize": route_all_externalize(load(a.src)),
        "random": route_random(load(a.src)),
        "ours": route_ours(load(a.src), kappa_max=a.kappa_max),
    }
    names = sorted({c for r in rules.values() for c in r})
    print("| cluster | n | repaired | kappa_bar | levels | " + " | ".join(rules) + " |")
    print("|---|---|---|---|---|" + "---|" * len(rules))
    by = {r["cluster"]: r for r in rows}
    for name in names:
        r = by.get(name, {})
        kb = "" if r.get("kappa_bar") is None else f"{r['kappa_bar']:.3f}"
        print(f"| {name} | {r.get('n','')} | {r.get('rep','')} | {kb} | {r.get('levels','')} | " +
              " | ".join(rules[k].get(name, "") for k in rules) + " |")
    if a.out:
        Path(a.out).write_text(json.dumps({"clusters": rows, "routes": rules}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
