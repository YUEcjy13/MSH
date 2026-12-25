"""Re-score candidate actions with theta0's *own* lead-in instead of the teacher's.

Why this exists
---------------
Every measured ``ell`` in this project scores a candidate's **whole assistant
message**.  But in AppWorld the agent's own turns never start with a code fence:
0 of 16 assistant turns in a sampled trajectory, and 0 of 33 ladder repairs, begin
with ```` ``` ````.  So the target always opens with a token theta0 would not
produce, which is why ``first_mismatch == 0`` for 315/315 A1 candidates and 32/33
ladder rows, and why the worst three tokens carry a median 88% of ``ell``.

That inflates ``ell`` in two different ways, and the two are confounded with
exactly the contrast the paper is about:

* **A1 candidates** are bare fenced code with no narration (the proposal prompt
  said "no explanation"), so the mismatch is a pure *format* effect: the model
  wants to narrate first.  Nothing about the corrective action's content is
  implicated.
* **Ladder L4 vs L0-L3** differs in *who wrote the prose* as well as who wrote
  the code.  The paired 9/9 result therefore cannot separate "teacher code is
  alien" from "teacher prose is alien" -- restricting to decision tokens
  (``ell_K``) does not fix it, because the decision tokens are still conditioned
  on the teacher's prose.

This script removes the confound by generating theta0's own lead-in and then
teacher-forcing only the candidate's code behind it.  Per row it reports:

``ell_total_teacher_lead``  the current definition -- whole candidate message
``ell_code_teacher_lead``   candidate code incl. fence, behind the candidate's prose
``ell_code_own_lead``       candidate code incl. fence, behind theta0's own prose
``ell_body_own_fence``      candidate code *body*, behind theta0's prose **and**
                            theta0's own fence -- the fence is the single worst
                            token in 378 of 945 worst-three slots, so counting it
                            inflates every ell by a similar amount
``ell_lead_own``            theta0's own lead-in only (prose + its fence); a greedy
                            sample, so it should be cheap

The contrasts to read off:

* ``ell_code_own_lead`` vs ``ell_code_teacher_lead`` = how much of the measured
  barrier is lead-in mismatch rather than an alien action;
* ``ell_body_own_fence`` vs ``ell_code_own_lead`` = how much is the fence token
  itself.  This one moves **threshold membership** (ell <= 6.91) but not
  comparisons between candidates, since every candidate pays it;
* whether the teacher-vs-student gap survives in ``ell_code_own_lead`` -- if it
  does, the paired claim is clean; if it collapses, the claim was about prose.

Note that no single variant is "the" ell, and the right one depends on the
question.  When the candidate's prose is theta0's own (ladder L0-L3, which are
student resamples), the joint likelihood over the whole message is the right
quantity: replacing its prose with a freshly generated one breaks the
prose/code coupling and *raises* ell.  When the prose is foreign (L4, and every
A1 candidate, which are bare fenced code with no narration at all), only the code
should count, conditioned on theta0's own lead-in.  ``ell_total_teacher_lead``
and ``ell_body_own_fence`` bracket the two cases; report both.

Predictions, written down in advance:

1. ``ell_lead_own`` is small (theta0's own greedy text is near-certain).
2. ``ell_code_own_lead < ell_code_teacher_lead`` for most rows.
3. If A1's ``min ell_body_own_fence`` drops below 6.91, the emittable set is
   larger than 3 and the per-action dose-response can be measured below threshold.

Usage::

    python -m scripts.rescore_own_leadin \
        --data runs/b2/s3/a1_candidates.jsonl \
        --base $MODEL --theta0 runs/b2/warmstart_adapter_3seed \
        --out runs/b2/s3/a1_own_leadin.json --max-lead-tokens 400
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FENCE = "```python"


def split_lead_and_code(content: str) -> tuple[str, str]:
    """Return ``(lead, code)`` where ``code`` starts at the opening fence.

    ``code`` keeps both fences so it can be spliced behind any lead-in.  Rows with
    no fence have no separable code and are reported as such rather than scored.
    """
    i = content.find(FENCE)
    if i < 0:
        return content, ""
    return content[:i], content[i:]


def tail_logprobs(model, ids: torch.Tensor, n_prompt: int) -> torch.Tensor:
    """Log-probability of each token after the prompt, in one forward pass.

    ``logits_to_keep`` keeps the LM head off the long prefix, which matters for
    12k-token AppWorld contexts.
    """
    T = int(ids.shape[1])
    n_target = T - n_prompt
    logits = model(input_ids=ids, logits_to_keep=n_target + 1).logits
    # position n_prompt-1 predicts token n_prompt, and so on
    lp = torch.log_softmax(logits[0, :-1].float(), dim=-1)
    tgt = ids[0, n_prompt:]
    assert lp.shape[0] == tgt.shape[0], (lp.shape, tgt.shape)
    return lp.gather(1, tgt.unsqueeze(1)).squeeze(1)


def span_sum(tok_lp: torch.Tensor, offsets: list[list[int]], start: int, end: int) -> float:
    """Sum of ``-logprob`` over the tokens overlapping character span [start, end)."""
    total = 0.0
    for i, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s < end and e > start:
            total += float(-tok_lp[i])
    return total


def classify_tokens(detail: list[dict], text: str) -> list[dict]:
    """Attach a coarse position class to each scored token of the code body."""
    out = []
    for d in detail:
        s, e, t = d["cs"], d["ce"], d["tok"]
        if "```" in text[max(0, s - 3):e + 3]:
            c = "fence"
        else:
            line = text.rfind("\n", 0, s) + 1
            seg = text[line:s]
            if seg.count('"') % 2 == 1:
                c = "string"
            elif re.match(r"[A-Za-z_][A-Za-z0-9_]*$", t.strip()) and text[e:e + 40].lstrip().startswith("("):
                c = "api_name"
            elif re.match(r"[A-Za-z_][A-Za-z0-9_]*$", t.strip()) and text[e:e + 40].lstrip().startswith("="):
                c = "arg_name"
            else:
                c = "other"
        out.append({**d, "cls": c})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--theta0", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lead-tokens", type=int, default=400)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump-tokens", action="store_true")
    a = ap.parse_args()

    from peft import PeftModel

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.limit:
        rows = rows[: a.limit]

    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    if a.theta0:
        model = PeftModel.from_pretrained(model, a.theta0, is_trainable=False,
                                          local_files_only=True)
        model = model.merge_and_unload()
    model.eval()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for idx, r in enumerate(rows, 1):
        msgs = r["messages"]
        assert msgs[-1]["role"] == "assistant", r["task_id"]
        content = str(msgs[-1].get("content") or "")
        lead, code = split_lead_and_code(content)
        entry = {"task_id": r["task_id"], "meta": r.get("meta", {}),
                 "n_lead_chars": len(lead), "n_code_chars": len(code)}
        if not code:
            entry["skipped"] = "no code fence in the candidate action"
            results.append(entry)
            continue

        prompt_ids = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True,
                                             return_tensors="pt").to("cuda")
        n_prompt = int(prompt_ids.shape[1])

        # --- theta0's own lead-in: greedy until it opens a code fence
        model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(prompt_ids, max_new_tokens=a.max_lead_tokens,
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        model.config.use_cache = False
        gen_text = tok.decode(gen[0, n_prompt:], skip_special_tokens=True)
        cut = gen_text.find(FENCE)
        entry["fence_reached"] = cut >= 0
        if cut < 0:
            # theta0 never opened a block within the budget; report and fall back to
            # the candidate's own lead-in only, so the row is still comparable.
            entry["note"] = f"no fence within {a.max_lead_tokens} tokens"
            own_lead = ""
        else:
            own_lead = gen_text[:cut]
        entry["own_lead_chars"] = len(own_lead)

        def score(target: str, span_start: int, span_end: int, dump: bool = False):
            """Return (ell over [span_start, span_end), ell over the whole target, n tokens)."""
            enc = tok(target, add_special_tokens=False, return_offsets_mapping=True)
            t_ids = torch.tensor([enc["input_ids"]], device="cuda")
            ids = torch.cat([prompt_ids, t_ids], dim=1)
            with torch.no_grad():
                lp = tail_logprobs(model, ids, n_prompt)
            offs = enc["offset_mapping"]
            assert len(offs) == t_ids.shape[1], (len(offs), t_ids.shape)
            ell = span_sum(lp, offs, span_start, span_end)
            n_tok = sum(1 for s, e in offs if e > s and s < span_end and e > span_start)
            if dump:
                toks = [tok.decode([int(i)]) for i in t_ids[0]]
                detail = [{"i": i, "tok": toks[i], "nll": round(float(-lp[i]), 3),
                           "cs": int(s), "ce": int(e)}
                          for i, (s, e) in enumerate(offs)
                          if e > s and s < span_end and e > span_start]
                return ell, float(-lp.sum()), n_tok, detail, target
            return ell, float(-lp.sum()), n_tok

        # (a) current definition: the whole candidate message
        entry["ell_total_teacher_lead"], _, entry["n_tokens_total"] = score(
            content, 0, len(content))
        # (b) candidate code (fence included), behind the candidate's own prose
        entry["ell_code_teacher_lead"], _, entry["n_tokens_code"] = score(
            content, len(lead), len(content))
        if own_lead:
            # (c) candidate code (fence included), behind theta0's own prose
            spliced = own_lead + code
            entry["ell_code_own_lead"], _, _ = score(spliced, len(own_lead), len(spliced))
            # (d) candidate code *body* (fence excluded), behind theta0's own prose
            #     AND theta0's own fence.  The fence is the single worst token in
            #     378 of 945 worst-three slots, so counting it inflates every ell by
            #     a similar amount: it does not move comparisons, but it does move
            #     threshold membership (ell <= 6.91).
            own_fence = gen_text[:cut + len(FENCE)]
            body = code[len(FENCE):]
            spliced2 = own_fence + body
            entry["ell_body_own_fence"], _, entry["n_tokens_body"] = score(
                spliced2, len(own_fence), len(spliced2))
            if a.dump_tokens:
                _, _, _, detail, txt = score(spliced2, len(own_fence), len(spliced2), dump=True)
                entry["body_tokens"] = classify_tokens(detail, txt)
            # theta0's own lead-in *only* (prose + its fence), which by construction
            # is a greedy sample and should be cheap.
            entry["ell_lead_own"], _, entry["n_tokens_lead"] = score(
                own_fence, 0, len(own_fence))
        else:
            entry["ell_code_own_lead"] = None
            entry["ell_body_own_fence"] = None
            entry["ell_lead_own"] = None
        results.append(entry)

        if a.dump_tokens:
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
            print(json.dumps({"done": idx, "of": len(rows)}), flush=True)

        if idx % 25 == 0:
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
            print(json.dumps({"done": idx, "of": len(rows),
                              "fence_reached": sum(1 for e in results
                                                   if e.get("fence_reached"))},
                             ensure_ascii=False), flush=True)

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    ok = [e for e in results if e.get("ell_code_own_lead") is not None]
    print(json.dumps({"n": len(results), "n_scored_with_own_lead": len(ok),
                      "out": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
