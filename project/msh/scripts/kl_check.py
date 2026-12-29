"""Direct check that the KL term is live (work order 2026-12-29h, task A).

The training-run smoke cannot answer this: at 1024 tokens under the new parser
almost every turn is a parse failure, so every advantage is 0, the gradient is 0,
the optimizer step is a no-op, and the LoRA adapter stays exactly zero -- which
means policy == reference and KL == 0 no matter how the term is wired.

So perturb the adapter on purpose and check the term moves:

  * with a randomly perturbed LoRA B, policy != ref, and
    kl_loss must be > 0 and finite;
  * with kl_coef=0 the loss must equal the policy term alone;
  * the gradient must be finite.

CPU is not enough here (the model is bf16 on cuda), so this runs on a GPU but
needs no environment: two synthetic turns, one forward each.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.hijack_grpo_sciworld import token_loss  # noqa: E402


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/model/Qwen3-4B-Thinking-2507"
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"; tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, trust_remote_code=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                             bias="none", task_type="CAUSAL_LM",
                                             target_modules="all-linear"))

    recs = [
        {"turns": [{"prompt": "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
                    "completion": "hi there", "ntok": 3}]},
        {"turns": [{"prompt": "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
                    "completion": "general kenobi", "ntok": 2}]},
    ]
    advs = [1.0, -1.0]
    out = {}

    # 1) adapter at initialisation (B == 0): policy == ref, KL must be exactly 0
    model.zero_grad()
    loss0, kl0 = token_loss(model, tok, recs, advs, kl_coef=0.01)
    gn0 = float(torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0))
    out["init"] = {"loss": loss0, "kl_loss": kl0, "grad_norm": gn0}

    # 2) perturb the adapter so policy != ref; KL must become positive
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.05)
    model.zero_grad()
    loss1, kl1 = token_loss(model, tok, recs, advs, kl_coef=0.01)
    gn1 = float(torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0))
    out["perturbed"] = {"loss": loss1, "kl_loss": kl1, "grad_norm": gn1}

    # 3) same batch, kl_coef=0 -> KL reported as 0 and loss == policy term
    model.zero_grad()
    loss2, kl2 = token_loss(model, tok, recs, advs, kl_coef=0.0)
    out["perturbed_no_kl"] = {"loss": loss2, "kl_loss": kl2}

    out["kl_ratio"] = kl1 / loss1 if abs(loss1) > 1e-12 else None
    out["finite"] = all(
        torch.isfinite(torch.tensor(v)).item()
        for d in (out["init"], out["perturbed"]) for v in d.values())
    print(json.dumps(out, indent=1))
    Path("runs/hijack_rl/kl_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
