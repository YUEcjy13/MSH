"""Evaluate a trained LoRA adapter on MATH-500 (work order 2027-01-03 §4).

The trainer does not evaluate inline, so each arm's final checkpoint is scored
here instead: 500 questions, the same prompt/sandbox/verifier as training, and
sampling at temperature 0.4 (the eval setting we have used throughout).

Usage:
  python -m scripts.math_eval --adapter runs/hijack_rl/p2_ckpt_biTraj \
      --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
      --out runs/hijack_rl/eval_biTraj.json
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

from agent_system.environments.informal_math_training.projection import parse_math_action  # noqa: E402
from agent_system.environments.informal_math_training.utils.qwen_math import compute_score  # noqa: E402
from agent_system.environments.prompts.informal_math_training import get_policy_training_prompt  # noqa: E402
from scripts.math_probe import build_prompt, repair_stop_tag, strip_pre_think_echo  # noqa: E402
from tools.manager import InformalMathToolGroup  # noqa: E402


def load_math500(path):
    """MATH-500 jsonl, or OlympiadBench parquet (question / final_answer)."""
    if str(path).endswith(".parquet"):
        import ast
        import pandas as pd
        df = pd.read_parquet(path)
        out = []
        for _, r in df.iterrows():
            fa = r["final_answer"]
            try:
                lst = ast.literal_eval(fa) if isinstance(fa, str) else fa
            except Exception:
                lst = None
            # pandas hands back a numpy ndarray here, not a list: test for any
            # non-string sequence, otherwise the gold keeps its brackets and
            # nothing ever matches (all-zero OlympiadBench scores).
            if hasattr(lst, "__len__") and not isinstance(lst, (str, bytes)) and len(lst) > 0:
                gt = lst[0]
            else:
                gt = fa
            out.append({"question": str(r["question"]), "ground_truth": str(gt),
                        "level": str(r.get("difficulty", "")), "type": str(r.get("subfield", ""))})
        return out
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        out.append({"question": r["problem"], "ground_truth": str(r["answer"]),
                    "level": r.get("level", ""), "type": r.get("subject", "")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/seu_nvme/ogai/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint dir; omit for the base model")
    ap.add_argument("--data", default=str(MSH / "dataset/math500/test.jsonl"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--samples", type=int, default=1,
                    help="samples per problem; the reported R is the per-problem mean "
                         "(avg@N), so the paired comparison stays per problem")
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--max-model-len", type=int, default=24576,
                    help="OlympiadBench questions can exceed 16k tokens")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enforce_eager=False,
              trust_remote_code=True, disable_log_stats=True,
              enable_lora=args.adapter is not None, max_lora_rank=16)
    lora = LoRARequest("eval", 1, args.adapter) if args.adapter else None
    tool = InformalMathToolGroup(log_requests=False,
                                 tool_config={"enable_python_code": True, "python_code_timeout": 30})
    tasks = load_math500(args.data)[:args.n]
    n_problems = len(tasks)
    if args.samples > 1:
        tasks = [t for t in tasks for _ in range(args.samples)]
    sp = SamplingParams(temperature=args.temperature, top_p=1.0, top_k=50,
                        max_tokens=args.max_new, stop=["</python_code>", "</answer>"],
                        include_stop_str_in_output=True)

    st = [{"task": t, "memory": [], "actions": [], "turns": 0, "done": False,
           "tool_calls": 0} for t in tasks]
    for _ in range(args.max_steps):
        active = [s for s in st if not s["done"]]
        if not active:
            break
        prompts = [build_prompt(s["task"], s["turns"], s["memory"], args.max_steps) for s in active]
        outs = llm.generate(prompts, sp, lora_request=lora) if lora else llm.generate(prompts, sp)
        for s, o in zip(active, outs):
            text = repair_stop_tag(o.outputs[0].text)[0]
            s["turns"] += 1
            s["actions"].append(text)
            act, _ = parse_math_action(strip_pre_think_echo(text)[0])
            if act is None or act.name != "python_code" or s["turns"] >= args.max_steps:
                s["done"] = True
                continue
            s["tool_calls"] += 1
            res = tool.execute_tool("python_code", {"code": act.content})
            s["memory"].append(f"[Action {s['turns']}: '{text}', Observation {s['turns']}: '{str(res.get('text_result',''))[:4000]}']")

    raw = [float(compute_score("".join(s["actions"]), s["task"]["ground_truth"]) > 0)
           for s in st]
    if args.samples > 1:
        scores = [sum(raw[i:i + args.samples]) / args.samples
                  for i in range(0, len(raw), args.samples)]
        st = st[::args.samples]
    else:
        scores = raw
    by_level = {}
    for s, ok in zip(st, scores):
        by_level.setdefault(s["task"]["level"], []).append(ok)
    res = {"adapter": args.adapter, "n": len(st), "samples": args.samples,
           "n_problems": n_problems,
           "R": sum(scores) / max(len(scores), 1),
           "tool_call_traj_frac": sum(1 for s in st if s["tool_calls"] > 0) / max(len(st), 1),
           # per-task scores: every eval sees the same 500 problems in the same
           # order, so arm comparisons can be paired afterwards.  The paired SE is
           # far below the 3.07pp unpaired one (task difficulty dominates).
           "scores": scores, "scores_raw": raw,
           "tasks": [s["task"]["question"][:80] for s in st],
           "by_level": {k: {"n": len(v), "R": sum(v) / len(v)} for k, v in by_level.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
