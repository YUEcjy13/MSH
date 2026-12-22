"""HinT-SD-style token-level reverse KL on the student's own failed action.

Records are (prefix, target=failed action, feedback).  The trainable branch sees
the prefix without feedback; the stop-grad target branch sees the same prefix
plus the feedback.  Loss is KL(pi_without || sg[pi_with]) on target tokens.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--init-adapter', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=3e-6)
    ap.add_argument('--max-length', type=int, default=12288)
    ap.add_argument('--loss', choices=['kl', 'ce'], default='kl',
                    help="kl: hinge/reverse-KL on the failed action (does not move the "
                         "decision token, E21); ce: supervise the generated action itself")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16,
                                                device_map={'': 0}, local_files_only=True)
    model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True, local_files_only=True)
    # HinT-SD: train q,v only.
    for n, p in model.named_parameters():
        p.requires_grad = ('q_proj' in n or 'v_proj' in n) and p.requires_grad
    model.print_trainable_parameters()
    model.train()
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    def encode(prefix, target, extra=None):
        msgs = [dict(m) for m in prefix]
        if extra: msgs.append({'role': 'user', 'content': extra})
        pids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False)
        tids = tok(target, add_special_tokens=False)['input_ids']
        if len(pids) + len(tids) > a.max_length:
            tail = a.max_length - len(tids)
            pids = pids[:max(0, tail // 3)] + pids[-max(0, tail - tail // 3):]
        return torch.tensor([pids + tids], device='cuda'), len(pids), len(tids)
    for ep in range(a.epochs):
        total = 0.0; n = 0
        for r in rows:
            ids0, p0, nt = encode(r['prefix'], r['target'])
            logits0 = model(input_ids=ids0, logits_to_keep=nt + 1).logits[:, :-1].float()
            if a.loss == 'ce':
                labels = ids0[:, -nt:]
                loss = torch.nn.functional.cross_entropy(
                    logits0.reshape(-1, logits0.size(-1)), labels.reshape(-1))
            else:
                idsf, pf, nt2 = encode(r['prefix'], r['target'], r['feedback'])
                with torch.no_grad():
                    logitsf = model(input_ids=idsf, logits_to_keep=nt2 + 1).logits[:, :-1].float()
                lp = torch.log_softmax(logits0, dim=-1)
                q = torch.softmax(logitsf, dim=-1)
                loss = (lp.exp() * (lp - torch.log(q.clamp_min(1e-12)))).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0); opt.step()
            total += float(loss); n += 1
        print(f'epoch {ep+1}/{a.epochs} loss {total/max(n,1):.4f}', flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); model.save_pretrained(out); tok.save_pretrained(out)
    print('saved', out)

if __name__ == '__main__': main()
