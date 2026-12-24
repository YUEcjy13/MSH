"""Evolve the deployment harness's instruction template (harness self-evolution).

This is the rebuilt externalisation side: instead of one two-sentence note per
failure cluster, mutate the agent's whole instruction template over several
rounds with a population and Pareto selection, reflecting on full execution
traces.  See ``msh/harness_evolution`` for why.

Usage::

    python -m scripts.evolve_harness \
        --traces runs/b2/warm/seed100 runs/b2/warm/seed101 \
        --split dev_val --protected-split dev_sel \
        --alias theta0 --repeats 4 --rounds 3 --proposals 2 \
        --out runs/b2/harness_evo

Each round costs one evaluation per proposal on the validation split, so
``rounds * proposals`` evaluations in total.  Nothing here trains weights.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True,
                    help="directories with trajectory json files; only failures are used")
    ap.add_argument("--split", default="dev_val", help="validation split for scoring")
    ap.add_argument("--protected-split", default="",
                    help="split whose tasks the base already solves; a candidate may not "
                         "lose more than --protected-tolerance on them")
    ap.add_argument("--protected-tolerance", type=float, default=0.0)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--proposals", type=int, default=2)
    ap.add_argument("--n-traces", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-prompt", default="",
                    help="path to the starting template (default: the stock AppWorld one)")
    a = ap.parse_args()

    from msh.agent import PROMPTS_ROOT
    from msh.backends import RolloutBackend
    from msh.harness import DeploymentHarness
    from msh.harness_evolution import (REFLECT_PROMPT, HarnessCandidate,
                                       HarnessEvolution, _trace_text)
    from msh.llm import ChatModel
    from msh.splits import load_splits
    from msh.trace import Trajectory

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    val_ids = list(splits[a.split])
    prot_all = list(splits[a.protected_split]) if a.protected_split else []

    base_text = (Path(a.base_prompt).read_text() if a.base_prompt
                 else (PROMPTS_ROOT / "react_code_agent_instructions.txt").read_text())

    # failed trajectories drive the reflection
    trajs = []
    for root in a.traces:
        for p in sorted(glob.glob(f"{root}/**/*.json", recursive=True)):
            try:
                tr = Trajectory.load(p)
            except Exception:
                continue
            if tr.success is False and tr.steps:
                trajs.append(tr)
    print(json.dumps({"failed_trajectories": len(trajs), "val_tasks": len(val_ids)},
                     ensure_ascii=False), flush=True)

    rb = RolloutBackend(max_steps=a.max_steps, workers=a.workers, seed=a.seed,
                        model_name=a.alias)
    teacher = ChatModel()

    def evaluate(cand: HarnessCandidate) -> dict[str, float]:
        h = DeploymentHarness(harness_id=f"evo_{cand.id}", prompt_template=cand.prompt_text)
        by_task = rb.rollout_repeats(val_ids, h, repeats=a.repeats, model_name=a.alias,
                                     out_dir=str(out / "rollouts" / cand.id))
        rates = {t: sum(1 for x in v if x.success) / len(v)
                 for t, v in by_task.items() if v}
        return rates

    def propose(prompt: str, traces: list, clusters: list[str]) -> str:
        body = REFLECT_PROMPT.format(
            placeholders=" / ".join(("{{ instruction }}", "{{ main_user }}",
                                     "{{ app_descriptions }}")),
            prompt=prompt,
            traces="\n\n".join(_trace_text(t) for t in traces),
            clusters=", ".join(clusters) or "(none)")
        return teacher.chat([{"role": "user", "content": body}],
                            tag="harness_evo", max_tokens=8000).content or ""

    base = HarnessCandidate(id="base", prompt_text=base_text)
    evaluate(base)
    print(json.dumps({"base_mean": base.mean}, ensure_ascii=False), flush=True)

    protected = [t for t in prot_all if t in (base.scores or {})] or [
        t for t, v in (base.scores or {}).items() if v > 0.5]
    evo = HarnessEvolution(propose, evaluate, val_ids=val_ids, protected_ids=protected,
                           protected_tolerance=a.protected_tolerance, pool=[base])
    print(json.dumps({"protected_tasks": len(protected)}, ensure_ascii=False), flush=True)

    history = []
    for r in range(a.rounds):
        kept = evo.step(trajs, clusters=[], n_proposals=a.proposals, n_traces=a.n_traces)
        history.append({"round": r, "accepted": [c.id for c in kept], **evo.summary()})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        (out / "pool.json").write_text(
            json.dumps([c.to_dict() for c in evo.pool], ensure_ascii=False, indent=1))
        (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=1))

    best = evo.best()
    if best is not None:
        (out / "best_prompt.txt").write_text(best.prompt_text)
        (out / "best.json").write_text(json.dumps(
            {"id": best.id, "mean": best.mean, "provenance": best.provenance,
             "parent_id": best.parent_id, "rationale": best.meta.get("rationale", "")},
            ensure_ascii=False, indent=1))
    print(json.dumps({"done": True, "best": evo.summary()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
