"""Synthetic emission experiment: does decision count or action length drive the barrier?

The generator and the matcher live in ``msh.synthetic`` (pure CPU, tested).  This
driver does the three GPU steps:

1. **score** -- per-token logprobs for every ``a*``, split into ``ell`` (all
   action tokens) and ``ell_K`` (decision tokens only, exact by construction);
2. **train** -- one LoRA run over the whole grid, equal budget per cell;
3. **measure** -- post-training emission, judged on decision content
   (formatting invariant) and on literal exact match for contrast.

Usage::

    python -m scripts.synth_emission --model /path/Qwen3-4B-Instruct-2507 \
        --out runs/synth/emission --n-per-cell 20 --epochs 8

Nothing here needs AppWorld.  The base instruct model is the intended subject:
the point is to isolate the emission question, not to reproduce AppWorld numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _action_messages(task) -> list[dict]:
    """The context at which ``a*`` should be emitted.

    The catalogue is part of the context: picking the right operation out of
    twelve is the decision the grid is meant to make non-trivial.
    """
    from msh.synthetic import catalog_text

    return [
        {"role": "system", "content": "You are an operations agent. Emit Python that "
                                       "calls the listed APIs with exactly the given "
                                       "arguments, in the given order. Reply with one "
                                       "```python block and nothing else.\n\n"
                                       + catalog_text()},
        {"role": "user", "content": task.instruction},
    ]


def score_actions(tasks, model_path: str, max_length: int = 8192) -> list[dict]:
    """ell and ell_K per action, from one teacher-forced forward pass each.

    The scored target is the **fenced** block, because that is what the prompt
    asks for and what ``measure_emission`` parses.  Scoring bare code would put
    the fence mismatch on the first action token -- an API name in the short
    format, a comment in the long format -- and bias ell_K across F for reasons
    unrelated to the grid.  See ``msh.synthetic.fenced``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from msh.synthetic import FENCE_OPEN, fenced, token_is_decision

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    model.eval()
    model.config.use_cache = False

    out = []
    shift = len(FENCE_OPEN)
    with torch.no_grad():
        for t in tasks:
            prompt_ids = tok.apply_chat_template(_action_messages(t), add_generation_prompt=True,
                                                return_tensors="pt")
            act_ids = tok(fenced(t.action.text), add_special_tokens=False, return_tensors="pt",
                          return_offsets_mapping=True)
            ids = torch.cat([prompt_ids, act_ids["input_ids"]], dim=1).to("cuda")
            logits = model(input_ids=ids).logits
            n_prompt = prompt_ids.shape[1]
            # logprob of each action token, predicted from the previous position
            lp = torch.log_softmax(logits[0, n_prompt - 1:-1].float(), dim=-1)
            tgt = ids[0, n_prompt:]
            tok_lp = lp.gather(1, tgt.unsqueeze(1)).squeeze(1)

            ell = float(-tok_lp.sum())
            ell_k = 0.0
            n_dec_tok = 0
            for i, (s, e) in enumerate(act_ids["offset_mapping"][0].tolist()):
                # offsets are into the fenced string; decision spans are into the
                # bare code, so shift them back before testing for overlap.
                if token_is_decision(int(s) - shift, int(e) - shift, t.action):
                    ell_k += float(-tok_lp[i])
                    n_dec_tok += 1
            out.append({"task_id": t.task_id, "n_decisions": t.n_decisions, "fmt": t.fmt,
                        "n_action_tokens": int(tgt.shape[0]), "n_decision_tokens": n_dec_tok,
                        "ell": ell, "ell_k": ell_k,
                        "p_emit": float(torch.exp(tok_lp.sum())) if ell < 700 else 0.0,
                        "p_emit_k": float(torch.exp(torch.tensor(-ell_k)))})
    return out


def build_training_rows(tasks) -> list[dict]:
    """SFT rows: the context plus the action, supervising the whole action.

    The assistant content is the **fenced** block, matching both what the prompt
    asks for and what ``score_actions`` scores.  Training on bare code while
    scoring and measuring the fenced form would make the three stages disagree
    about what ``a*`` is.

    Equal budget per cell comes from the grid itself (same ``n_per_cell``), so no
    padding trick is needed.
    """
    from msh.synthetic import fenced

    rows = []
    for t in tasks:
        msgs = _action_messages(t) + [{"role": "assistant", "content": fenced(t.action.text)}]
        rows.append({"task_id": t.task_id, "messages": msgs,
                     "assistant_loss": [{"message_index": len(msgs) - 1, "mode": "full"}],
                     "meta": {"n_decisions": t.n_decisions, "fmt": t.fmt,
                              "source": "synthetic_emission"}})
    return rows


def measure_emission(tasks, model_path: str, adapter_path: str = "",
                     temperature: float = 0.0) -> list[dict]:
    """Post-training emission, judged on decision content and on literal match."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from msh.synthetic import emission_success, literal_match

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False,
                                          local_files_only=True)
    model.eval()

    out = []
    with torch.no_grad():
        for t in tasks:
            ids = tok.apply_chat_template(_action_messages(t), add_generation_prompt=True,
                                          return_tensors="pt").to("cuda")
            gen = model.generate(ids, max_new_tokens=1200, do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            if "```python" in text:
                text = text.split("```python", 1)[1].split("```", 1)[0]
            out.append({"task_id": t.task_id, "n_decisions": t.n_decisions, "fmt": t.fmt,
                        "emitted": text,
                        "decision_match": emission_success(text, t.action.calls),
                        "literal_match": literal_match(text, t.action.text)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base instruct model path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--stage", default="all", choices=["all", "score", "train", "measure"])
    ap.add_argument("--adapter", default="", help="trained adapter for --stage measure")
    a = ap.parse_args()

    from msh.synthetic import make_grid

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = make_grid(n_per_cell=a.n_per_cell, seed=a.seed)
    print(json.dumps({"n_tasks": len(tasks),
                      "cells": sorted({(t.n_decisions, t.fmt) for t in tasks})},
                     ensure_ascii=False), flush=True)

    if a.stage in ("all", "score"):
        scores = score_actions(tasks, a.model)
        (out / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1))
        # zero-shot emission is the control: it says how much headroom each cell has
        zs = measure_emission(tasks, a.model, adapter_path="")
        (out / "zeroshot.json").write_text(json.dumps(zs, ensure_ascii=False, indent=1))
        print(json.dumps({"scored": len(scores), "zeroshot": len(zs)}, ensure_ascii=False))

    if a.stage in ("all", "train"):
        rows = build_training_rows(tasks)
        data = out / "train.jsonl"
        with open(data, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"train_rows": len(rows), "data": str(data)}, ensure_ascii=False))
        print("next: train with scripts.train_sft --data <above> --epochs "
              f"{a.epochs} --lr {a.lr} --out {out}/adapter", flush=True)

    if a.stage in ("all", "measure"):
        res = measure_emission(tasks, a.model, adapter_path=a.adapter)
        (out / "emission.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(json.dumps({"measured": len(res)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
