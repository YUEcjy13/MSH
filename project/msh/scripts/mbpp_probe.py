"""MBPP+ rollout probe: persist per-turn roles and compare the two projections.

Work order 2026-12-31f P0-1.  The 12 M1 runs only persisted ``{args, metrics}``,
so the rec-turn statistics the order asks for cannot be recovered offline; this
probe re-collects them with one rollout-only pass (no training, no gradients).

Reuses ``hijack_grpo_mbpp`` wholesale -- same env, same gate, same role rule
(``rec`` = the attempt right after an ``err``), same retry budget -- so the
numbers are comparable with M1.

Reported:
  * failed trajectories that contain a rec turn, and the rec token mass share
  * group-level vs trajectory-level trigger rate for err and rec
  * removed gradient mass share for both, which fixes the Scale-Matched factor
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.hijack_grpo_mbpp import MODEL, rollout, _split_tasks  # noqa: E402


def analyse(rows, g):
    groups = [rows[i:i + g] for i in range(0, len(rows), g)]
    for grp in groups:
        R = [r["reward"] for r in grp]
        mu = sum(R) / len(R)
        sd = (sum((x - mu) ** 2 for x in R) / len(R)) ** 0.5
        for r in grp:
            r["adv"] = (r["reward"] - mu) / sd if sd > 0 else 0.0

    def turns(r, role):
        return [t for t in r["turns"] if t["role"] == role]

    failed = [r for r in rows if r["reward"] <= 0]
    rec_failed = [r for r in failed if turns(r, "rec")]
    tot_tok = sum(t["ntok"] for r in rows for t in r["turns"]) or 1
    rec_tok_failed = sum(t["ntok"] for r in failed for t in turns(r, "rec"))

    # group-level trigger: the group's mean advantage over that role's up-to-1 tokens
    def trig(scheme):
        err_g = rec_g = 0
        removed = total = 0.0
        for grp in groups:
            def mass(role):
                vals = []
                for r in grp:
                    for t in turns(r, role):
                        vals.extend([r["adv"]] * t["ntok"])
                return vals
            e, c = mass("err"), mass("rec")
            m_e = sum(e) / len(e) if e else None
            m_c = sum(c) / len(c) if c else None
            for r in grp:
                a = r["adv"]
                for t in r["turns"]:
                    total += abs(a) * t["ntok"]
                has_e = bool(turns(r, "err"))
                has_c = bool(turns(r, "rec"))
                if scheme == "group":
                    if has_e and m_e is not None and m_e > 0:
                        err_g += 0
                    if has_c and m_c is not None and m_c < 0:
                        rec_g += 0
                    # group shift removes (mean - 0) x tokens only when mean crosses 0
                    for t in r["turns"]:
                        if t["role"] == "err" and m_e is not None and m_e > 0:
                            removed += max(0.0, a) * t["ntok"] - max(0.0, a - m_e) * t["ntok"]
                        if t["role"] == "rec" and m_c is not None and m_c < 0:
                            removed += abs(min(0.0, a)) * t["ntok"] - abs(min(0.0, a - m_c)) * t["ntok"]
                else:
                    if has_e and a > 0:
                        removed += a * sum(t["ntok"] for t in turns(r, "err"))
                    if has_c and a < 0:
                        removed += (-a) * sum(t["ntok"] for t in turns(r, "rec"))
            if scheme == "group":
                err_g += int(any(bool(turns(r, "err")) for r in grp) and m_e is not None and m_e > 0)
                rec_g += int(any(bool(turns(r, "rec")) for r in grp) and m_c is not None and m_c < 0)
            else:
                err_g += int(any(bool(turns(r, "err")) and r["adv"] > 0 for r in grp))
                rec_g += int(any(bool(turns(r, "rec")) and r["adv"] < 0 for r in grp))
        return {"err_groups": err_g, "rec_groups": rec_g,
                "frac_err_groups": err_g / max(len(groups), 1),
                "frac_rec_groups": rec_g / max(len(groups), 1),
                "removed_mass": removed, "total_mass": total,
                "removed_share": removed / total if total else None}

    return {
        "n_traj": len(rows), "n_groups": len(groups),
        "n_failed": len(failed),
        "failed_with_rec": len(rec_failed),
        "failed_with_rec_frac": len(rec_failed) / max(len(failed), 1),
        "rec_tok_mass_share_in_failed": rec_tok_failed / tot_tok,
        "n_err_turns": sum(len(turns(r, "err")) for r in rows),
        "n_rec_turns": sum(len(turns(r, "rec")) for r in rows),
        "group": trig("group"), "traj": trig("traj"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hijack_rl/mbpp_probe.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"; tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, trust_remote_code=True)
    model.config.use_cache = False
    model.eval()

    train, _ = _split_tasks()
    tasks = train[:args.prompts]
    rs = rollout(model, tok, tasks, args.g, args.seed, retries=True)
    rows = [{"task_id": r.task, "reward": r.reward,
             "turns": [{"role": t.role, "ntok": t.ntok} for t in r.turns]} for r in rs]
    res = analyse(rows, args.g)
    res.update({"model": args.model, "prompts": args.prompts, "g": args.g, "seed": args.seed})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
