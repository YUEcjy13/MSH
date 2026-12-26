"""LoRA-SFT for Qwen3-4B on exported AppWorld SFT JSONL.

Run in an environment with CUDA torch + transformers + peft (e.g. MSH/envs/vllm):

  python -m scripts.train_sft \
    --data data/sft/warmstart.jsonl \
    --out runs/sft/warmstart_r0 \
    --epochs 1 --max-length 8192

The dataset builder masks user/system tokens and trains only on assistant
messages. ``assistant_loss`` modes from msh.splice are honoured: ``full`` trains
the whole assistant message, ``code_only`` heuristically trains the code block,
``none`` masks it. This is deliberately simple; the MSH-specific weighting is
stored in the JSONL ``weight`` field and applied by the data sampler later.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset


def _code_span(text: str) -> tuple[int, int] | None:
    m = re.search(r"```python\n(.*?)```", text, flags=re.DOTALL)
    return (m.start(), m.end()) if m else None


def _truncate_head_tail(ids: list[int], labels: list[int], max_length: int,
                        weights: list[float] | None = None):
    """Keep both the task instruction (head) and the final success actions (tail).

    AppWorld trajectories have a median length above 10k tokens. Plain
    ``ids[:max_length]`` drops the terminal ``complete_task`` call for most
    samples, leaving the model trained only on the middle of a task. We instead
    keep a fixed head (system + user instruction, up to 4096 tokens) and fill
    the remaining budget with the tail, where the reward-relevant actions live.

    When ``weights`` is given it is truncated with the same head/tail split and
    returned as a third value; otherwise the historical two-value API is kept.
    """
    if len(ids) <= max_length:
        return (ids, labels, weights) if weights is not None else (ids, labels)
    head = min(4096, max_length // 3)
    tail = max_length - head
    if weights is not None:
        return ids[:head] + ids[-tail:], labels[:head] + labels[-tail:], weights[:head] + weights[-tail:]
    return ids[:head] + ids[-tail:], labels[:head] + labels[-tail:]


def weighted_causal_lm_loss(logits, labels, weights):
    """Token-level weighted causal-LM loss (v0.3.1 eq. (3)).

    ``weights`` is 1 for ordinary supervised tokens, ``w(a*)`` only for the
    repaired action, and 0 for masked/ignored tokens. Normalizing by the total
    weight keeps the loss scale comparable to ordinary SFT.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_weights = weights[..., 1:].contiguous()
    losses = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    )
    w = shift_weights.reshape(-1)
    valid = shift_labels.reshape(-1).ne(-100)
    # Normalize by supervised-token count, not by the weight sum.  Otherwise a
    # Repair-Only sample (all supervised tokens share one kappa weight) would
    # cancel its weight entirely: sum(w*CE)/sum(w) == mean(CE).
    return (losses * w).sum() / valid.sum().clamp(min=1)


class SFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.records = records
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def _build(self, rec: dict) -> dict:
        """Render the full chat once and map assistant character spans to tokens.

        Qwen's template adds an empty ``<think>`` block only to the *last*
        assistant message, so incremental prefix rendering is not stable. The
        full-text + offset-mapping approach is stable and exact: we find each
        assistant content in the rendered text and mark the overlapping tokens.
        """
        messages = rec["messages"]
        modes = {x["message_index"]: x["mode"] for x in rec.get("assistant_loss", [])}
        seg_weights = {x["message_index"]: float(x.get("weight", 1.0))
                       for x in rec.get("assistant_loss", [])}
        # Optional per-segment character sub-spans (msh.preference.diff_spans):
        # supervise only the tokens where the repair differs from the student's
        # own action, instead of the whole action.  Plain SFT on a* pushes the
        # model towards an arbitrary realisation of the ~80% it already agrees
        # with, which is what made the S3/P0 trained states worse than warm-only.
        seg_spans = {x["message_index"]: x.get("spans") for x in rec.get("assistant_loss", [])}
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        labels = [-100] * len(ids)
        weights = [0.0] * len(ids)

        search_pos = 0
        for i, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                # Advance past the rendered non-assistant message so an
                # assistant string that also appears in the few-shot system
                # prompt is not matched at the wrong offset.
                prefix_content = msg.get("content", "")
                pos = text.find(prefix_content, search_pos) if prefix_content else -1
                if pos >= 0:
                    search_pos = pos + len(prefix_content)
                continue
            mode = modes.get(i, "none")
            if mode not in ("full", "code_only"):
                continue
            content = msg.get("content", "")
            original = content
            # Qwen3's template treats the part after ``</think>`` as the visible
            # assistant content and moves the prefix into a reasoning block.
            # Align against the visible part, not the raw message.
            if "</think>" in content:
                content = content.split("</think>")[-1].lstrip("\n")
            start = text.find(content, search_pos)
            if start < 0:
                # Some templates normalise trailing whitespace; try the stripped form.
                stripped = content.strip()
                start = text.find(stripped, search_pos) if stripped else -1
                content = stripped
            if start < 0:
                # Last resort: align only the code block; this also handles
                # templates that wrap/strip the surrounding thought text.
                span = _code_span(content)
                if span is not None:
                    code_text = content[span[0]: span[1]]
                    start = text.find(code_text, search_pos)
                    if start >= 0:
                        content = code_text
                        mode = "code_only"
            if start < 0:
                # Do not kill a whole training run for one template quirk.
                continue
            end = start + len(content)
            search_pos = end
            # The chat template terminates every assistant turn with
            # ``<|im_end|>``.  It is not part of the message content, so label
            # it explicitly; otherwise the model never learns to stop.
            end_token = "<|im_end|>"
            end_span = (end, end + len(end_token)) if text.startswith(end_token, end) else None
            sub = seg_spans.get(i)
            if mode == "full" and sub and content is original:
                # edit-only supervision: only the tokens that differ from the
                # student's own action (offsets are relative to the content)
                spans = [(start + s, start + e) for s, e in sub
                         if 0 <= s < e <= len(content)]
            elif mode == "full":
                spans = [(start, end)]
            else:
                span = _code_span(content)
                spans = [(start + span[0], start + span[1])] if span else []
            if end_span is not None:
                spans.append(end_span)
            for j, (tok_start, tok_end) in enumerate(offsets):
                if tok_end <= tok_start:
                    continue
                if any(tok_start < b and tok_end > a for a, b in spans):
                    labels[j] = ids[j]
                    weights[j] = seg_weights.get(i, 1.0)

        ids, labels, weights = _truncate_head_tail(ids, labels, self.max_length, weights)
        if not any(x != -100 for x in labels):
            labels[-1] = ids[-1] if ids else -100
            weights[-1] = 1.0 if ids else 0.0
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }

    def __getitem__(self, idx):
        return self._build(self.records[idx])


def make_collator(tokenizer):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attn, weights = [], [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(torch.cat([x["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
            labels.append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
            weights.append(torch.cat([x["weights"], torch.zeros(pad, dtype=torch.float)]))
            attn.append(torch.cat([x["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "weights": torch.stack(weights),
            "attention_mask": torch.stack(attn),
        }

    return collate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("MSH_SFT_MODEL", ""))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-adapter", default="", help="continue training from this LoRA adapter (theta_t)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    a = ap.parse_args()

    from msh.config import MODEL_ROOT

    model_path = a.model or str(MODEL_ROOT / "Qwen3-4B-Instruct-2507")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(a.data) as f:
        records = [json.loads(line) for line in f if line.strip()]
    if a.limit:
        records = records[: a.limit]
    if not records:
        raise SystemExit("empty SFT data")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    class WeightedTrainer(Trainer):
        """Trainer that honours per-token weights from SFTDataset (eq. (3))."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Qwen forward has **kwargs, so HF would assume the model consumes
            # num_items_in_batch and skip dividing by gradient accumulation.
            # Our custom weighted loss does not, so force the standard scaling.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            weights = inputs.pop("weights", None)
            outputs = model(**inputs)
            if weights is None:
                loss = outputs.loss
            else:
                loss = weighted_causal_lm_loss(outputs.logits, inputs["labels"], weights)
            return (loss, outputs) if return_outputs else loss

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        device_map = {"": 0}
    else:
        dtype = torch.float32
        device_map = None
    print(f"model={model_path} dtype={dtype} device_map={device_map} records={len(records)}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, device_map=device_map, local_files_only=True
        )
    except TypeError:  # transformers >= 5 uses `dtype`
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map=device_map, local_files_only=True
        )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if a.init_adapter:
        # Continue the co-evolution from theta_t instead of resetting to a
        # fresh LoRA on the base model.
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True, local_files_only=True)
    else:
        lora = LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = SFTDataset(records, tok, a.max_length)
    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=a.seed,
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds, data_collator=make_collator(tok))
    trainer.train(resume_from_checkpoint=a.resume or None)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
