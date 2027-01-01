"""R-2: blind extraction sanity check for R-Prefix (work order 2027-01-07).

Not a gate.  Give the model ONLY the prefix, no question, forbid reasoning, and
allow a handful of tokens: if it can name the final answer, the prefix itself
carries the answer and must be tightened.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MSH = Path(__file__).resolve().parents[3]
for p in (str(MSH / "third_party/TACA"), str(MSH / "third_party/TACA/agent_system"),
          str(MSH / "project/msh")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_system.environments.informal_math_training.utils.qwen_math import compute_score  # noqa: E402
from scripts.math_probe import load_tasks  # noqa: E402
from scripts.rprefix import build_prefix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/seu_nvme/ogai/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", default=str(MSH / "dataset/math_lighteval/train.parquet"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--frac", type=float, default=0.27)
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--out", default="runs/hijack_rl/rprefix_leak.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.85, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True)
    tasks = load_tasks(args.data, args.n, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new)
    prompts = [("下面是某道数学题解答的开头（题目本身没有给出）。\n"
                f"{build_prefix(t.get('solution',''), frac=args.frac)}\n"
                "请只输出这道题的最终答案，不要任何推理或解释。") for t in tasks]
    outs = llm.generate(prompts, sp)
    hits = 0
    rows = []
    for t, o in zip(tasks, outs):
        text = o.outputs[0].text
        ok = compute_score(f"\\boxed{{{text.strip()}}}", t["ground_truth"]) > 0
        hits += ok
        rows.append({"gt": t["ground_truth"], "out": text[:40], "hit": bool(ok)})
    res = {"n": len(rows), "hit_rate": hits / max(len(rows), 1), "frac": args.frac,
           "note": "sanity check, not a gate; above chance means the prefix carries the answer"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    Path(args.out).with_suffix(".rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
