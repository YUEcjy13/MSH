"""Per-action internalization probe: how many optimizer steps until theta0 emits a*.

Why this exists
---------------
The paper's criterion is "an action can be internalized only if it is already
likely under the base model", i.e. ``ell <= -ln tau``.  Every experiment so far
either *defines* the emittable set from ``ell`` (E4, E38) or measures task
success on the 3 states that happen to pass (E10, E31, E32).  **No experiment
has measured post-training emission for more than 3 actions**, so the criterion's
predictive validity has never been tested -- and "ell predicts emittability" is
close to tautological if the outcome is never measured.

This probe measures the outcome directly, one action at a time:

* start from theta0 (base + the warm-start adapter, merged),
* attach a **fresh** LoRA for every action, so actions cannot interfere,
* train on that single action for up to ``--max-steps`` optimizer steps,
* after each step on a log-spaced schedule, teacher-force the action and record
  whether greedy decoding would reproduce it exactly (``exact``), the per-token
  argmax agreement, and the NLL.

The outcome variable is **steps-to-emit** (censored at ``--max-steps``), not a
single binary.  That matters: a fixed budget confounds "cannot be internalized"
with "needs more budget", which is exactly the alternative the paper claims to
have ruled out.  A log-spaced curve also turns the claim into a dose-response
statement, which is falsifiable in both directions:

* if steps-to-emit grows with ``ell`` at fixed length -> the criterion has
  predictive validity, and ``ell`` (not ``ell/L``) is the right dimension;
* if every action is memorized within a few steps regardless of ``ell`` ->
  the barrier is a capacity/length phenomenon and the criterion must be
  retracted;
* if steps-to-emit tracks ``L`` rather than ``ell`` -> "action length" is the
  real variable and the AppWorld ``ell ~ 0.6 L`` relation generalises.

Per-action training is the *most favourable* setting for internalization (no
interference from other examples), so a negative result here is strong; a
positive result should be followed up under the real mixed-data recipe.

Usage::

    python -m scripts.internalize_probe \
        --data runs/b2/s3/a1_candidates.jsonl \
        --meta runs/b2/s3/a1_logprobs.json \
        --base $MODEL --theta0 runs/b2/warmstart_adapter_3seed \
        --out runs/b2/s3/internalize_a1.json \
        --stratify-by ell --per-stratum 20 --max-steps 64

    # add the 33 ladder rows (they span ell = 1.2 .. 812) as anchors
    python -m scripts.internalize_probe ... \
        --extra-data runs/b2/s3/per_level_repair_only.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_sft import SFTDataset


# --------------------------------------------------------------------- scoring
def _suffix_start(labels: torch.Tensor) -> tuple[int, bool]:
    """First supervised position, and whether the supervised tokens are a suffix.

    Mirrors ``scripts.probe_repair_nll`` so the numbers are comparable: when the
    supervised action is the tail of the sequence we only run the LM head over
    that tail, which keeps a 12k context from materialising a [T, vocab] tensor.
    """
    sup = labels.ne(-100).nonzero(as_tuple=True)[0]
    T = int(labels.shape[0])
    K = int(sup[0]) if sup.numel() else T
    # The chat template leaves a trailing EOS (and sometimes a newline) out of
    # the assistant span.  Accept up to three trailing unsupervised tokens; the
    # loss mask ignores them.  A ratio test fails on very short actions.
    if not sup.numel():
        return T, False
    last = int(sup[-1])
    ok = bool(K > 0 and (T - 1 - last) <= 3 and labels[K:last + 1].ne(-100).all())
    return K, ok


def _tail_logits(model, ids: torch.Tensor, labels: torch.Tensor, K: int, ok: bool):
    """Logits aligned so that position i predicts ``labels[K + i]``."""
    T = int(ids.shape[1])
    if ok:
        logits = model(input_ids=ids, logits_to_keep=T - K + 1).logits
        return logits[..., :-1, :], labels[:, K:], K
    logits = model(input_ids=ids).logits
    return logits[..., :-1, :], labels[..., 1:], 0


@torch.no_grad()
def score(model, ids: torch.Tensor, labels: torch.Tensor) -> dict:
    """Teacher-forced NLL and greedy-reproduction statistics for one action."""
    K, ok = _suffix_start(labels[0] if labels.dim() > 1 else labels)
    if not ok:
        raise RuntimeError("supervised tokens are not a suffix; refusing to "
                           "materialise full logits for a long context")
    shift_logits, shift_labels, _ = _tail_logits(model, ids, labels, K, ok)
    mask = shift_labels.ne(-100)
    n = int(mask.sum())
    tgt = shift_labels.clamp_min(0)
    ce = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        tgt.reshape(-1), reduction="none").view(tgt.shape)
    nll = float((ce * mask).sum())
    hit = (shift_logits.argmax(-1) == tgt) & mask
    miss = ((shift_logits.argmax(-1) != tgt) & mask).nonzero(as_tuple=True)[0]
    first_bad = int(miss[0]) if miss.numel() else None
    return {"nll": nll, "tokens": n,
            "nll_per_token": nll / max(n, 1),
            "argmax_match_rate": int(hit.sum()) / max(n, 1),
            "exact": first_bad is None,
            "first_mismatch": first_bad}


def train_step(model, ids, labels, weights, opt, K: int, ok: bool) -> float:
    """One optimizer step on a single action, weighted exactly like ``train_sft``."""
    shift_logits, shift_labels, base = _tail_logits(model, ids, labels, K, ok)
    w = weights[:, K:] if ok else weights[:, 1:]
    mask = shift_labels.ne(-100)
    tgt = shift_labels.clamp_min(0)
    ce = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        tgt.reshape(-1), reduction="none").view(tgt.shape)
    denom = mask.sum().clamp_min(1)
    loss = (ce * w.to(ce.dtype) * mask).sum() / denom
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss)


# ------------------------------------------------------------------- selection
def stratified_ids(meta: dict, key: str, per_stratum: int, seed: int,
                   n_strata: int = 5) -> list[str]:
    """Pick ``per_stratum`` ids from each of ``n_strata`` quantile strata of ``meta[id][key]``.

    Stratifying on the predictor (rather than sampling at random) is what gives
    the low-``ell`` tail enough mass to estimate a dose-response curve; a random
    sample of 100 out of 315 would leave ~20 actions in the bottom quintile.
    """
    import random

    vals = [(i, float(m[key])) for i, m in meta.items() if key in m and m[key] is not None]
    if not vals:
        raise SystemExit(f"no usable values for --stratify-by {key!r}")
    vals.sort(key=lambda x: x[1])
    n_strata = max(1, min(n_strata, len(vals)))
    rng = random.Random(seed)
    out: list[str] = []
    for s in range(n_strata):
        lo = s * len(vals) // n_strata
        hi = (s + 1) * len(vals) // n_strata
        pool = [i for i, _ in vals[lo:hi]]
        rng.shuffle(pool)
        out.extend(pool[:per_stratum])
    return out


def load_meta(path: str) -> dict:
    """Accept either ``{adapter: {id: entry}}`` (probe output) or ``{id: entry}``."""
    raw = json.load(open(path))
    if not isinstance(raw, dict) or not raw:
        return {}
    nested = all(isinstance(v, dict) for v in raw.values()) and any(
        isinstance(x, dict) for v in raw.values() for x in v.values())
    if nested:
        # {adapter_name: {task_id: entry}} -- take the first adapter block.
        return next(iter(raw.values()))
    return raw


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="SFT-format jsonl of candidate actions")
    ap.add_argument("--extra-data", default="", help="jsonl always included (e.g. ladder rows)")
    ap.add_argument("--meta", default="", help="json with per-action ell / ell_k / tokens")
    ap.add_argument("--base", required=True)
    ap.add_argument("--theta0", default="", help="warm-start adapter merged into the base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stratify-by", default="", help="meta key to stratify on, e.g. ell")
    ap.add_argument("--per-stratum", type=int, default=20)
    ap.add_argument("--n-strata", type=int, default=5)
    ap.add_argument("--ids-file", default="", help="explicit id list, overrides --stratify-by")
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--eval-every", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    by_id = {r["task_id"]: r for r in rows}
    meta = load_meta(a.meta) if a.meta else {}

    if a.ids_file:
        wanted = [x.strip() for x in open(a.ids_file).read().replace(",", "\n").split() if x.strip()]
    elif a.stratify_by:
        wanted = stratified_ids(meta, a.stratify_by, a.per_stratum, a.seed, a.n_strata)
    else:
        wanted = list(by_id)
    missing = [i for i in wanted if i not in by_id]
    if missing:
        print(json.dumps({"warn_missing_ids": missing[:10], "n_missing": len(missing)}))
        wanted = [i for i in wanted if i in by_id]
    if a.limit:
        wanted = wanted[: a.limit]

    extra: list[dict] = []
    if a.extra_data:
        extra = [json.loads(l) for l in open(a.extra_data) if l.strip()]
        extra = [r for r in extra if r["task_id"] not in set(wanted)]
    selected = [by_id[i] for i in wanted] + extra
    print(json.dumps({"n_selected": len(selected), "n_extra": len(extra),
                      "stratify_by": a.stratify_by or None}, ensure_ascii=False), flush=True)

    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = SFTDataset(selected, tok, a.max_length)

    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    if a.theta0:
        model = PeftModel.from_pretrained(model, a.theta0, is_trainable=False,
                                          local_files_only=True)
        model = model.merge_and_unload()
    model.config.use_cache = False
    peft = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    # Snapshot the freshly initialised adapter so every action starts from the
    # same weights -- otherwise "steps-to-emit" also measures init luck.
    # Full 12k activations OOM even on an 80GB card; checkpointing keeps the
    # probe feasible without changing what is trained.
    peft.gradient_checkpointing_enable()
    peft.enable_input_require_grads()
    init = {k: v.detach().clone() for k, v in peft.state_dict().items() if "lora_" in k}
    trainable = [p for p in peft.parameters() if p.requires_grad]
    print(json.dumps({"trainable_params": sum(p.numel() for p in trainable)}), flush=True)

    schedule = sorted({0} | {int(x) for x in a.eval_every.split(",") if int(x) <= a.max_steps}
                      | {a.max_steps})
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for idx, (rec, item) in enumerate(zip(selected, ds), 1):
        ids = item["input_ids"].unsqueeze(0).to("cuda")
        labels = item["labels"].unsqueeze(0).to("cuda")
        weights = item["weights"].unsqueeze(0).to("cuda")
        K, ok = _suffix_start(labels[0])
        if not ok:
            results.append({"task_id": rec["task_id"], "skipped": "supervised tokens not a suffix"})
            continue

        peft.load_state_dict(init, strict=False)
        peft.train()
        opt = torch.optim.AdamW(trainable, lr=a.lr)
        curve, steps_to_emit = [], None
        for step in range(0, a.max_steps + 1):
            if step in schedule:
                peft.eval()
                s = score(peft, ids, labels)
                s["step"] = step
                curve.append(s)
                if s["exact"] and steps_to_emit is None:
                    steps_to_emit = step
                peft.train()
            if step == a.max_steps:
                break
            train_step(peft, ids, labels, weights, opt, K, ok)
        del opt

        m = meta.get(rec["task_id"], {})
        entry = {"task_id": rec["task_id"],
                 "meta": {k: rec.get("meta", {}).get(k) for k in
                          ("level", "msh_level", "source_task_id", "candidate", "source")},
                 "ell": m.get("nll", m.get("ell")),
                 "ell_k": m.get("ell_k"),
                 "n_tokens_supervised": curve[0]["tokens"] if curve else None,
                 "zero_shot_exact": curve[0]["exact"] if curve else None,
                 "zero_shot_argmax": curve[0]["argmax_match_rate"] if curve else None,
                 "steps_to_emit": steps_to_emit,
                 "censored": steps_to_emit is None,
                 "final_nll": curve[-1]["nll"] if curve else None,
                 "curve": curve}
        results.append(entry)
        if idx % 5 == 0:
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
            print(json.dumps({"done": idx, "of": len(selected),
                              "emitted": sum(1 for r in results if r.get("steps_to_emit") == 0)},
                             ensure_ascii=False), flush=True)

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    n_emit = sum(1 for r in results if not r.get("censored", True) and "skipped" not in r)
    print(json.dumps({"n": len(results), "emitted_within_budget": n_emit,
                      "out": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
