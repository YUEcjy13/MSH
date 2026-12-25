"""P1-a: one shared adapter over 40 actions at {1,2,4,8} epochs; per-action emission."""
import argparse, json, copy
from pathlib import Path
import torch

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True); ap.add_argument('--probe',required=True)
    ap.add_argument('--base',required=True); ap.add_argument('--theta0',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--epochs',default='1,2,4,8')
    ap.add_argument('--per-stratum',type=int,default=8); ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--max-length',type=int,default=8192)
    a=ap.parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.train_sft import SFTDataset
    from scripts.internalize_probe import _suffix_start, score

    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    rows=[json.loads(l) for l in open(a.data) if l.strip()]
    probs=json.load(open(a.probe))['theta0']
    rows=[r for r in rows if r['task_id'] in probs]
    rows.sort(key=lambda r: probs[r['task_id']]['nll'])
    n=len(rows); picked=[]
    for q in range(5):
        seg=rows[q*n//5:(q+1)*n//5]
        picked+=seg[:a.per_stratum]
    print(json.dumps({'n_rows':len(picked)}),flush=True)

    base=AutoModelForCausalLM.from_pretrained(a.base,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    base=PeftModel.from_pretrained(base,a.theta0,is_trainable=False,local_files_only=True).merge_and_unload()
    ds=SFTDataset(picked,tok,a.max_length)
    items=[ds[i] for i in range(len(ds))]
    results={}
    for ep in [int(x) for x in a.epochs.split(',') if x.strip()]:
        model=copy.deepcopy(base)
        peft=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
        opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=a.lr)
        steps=0
        for _ in range(ep):
            for it in items:
                ids=it['input_ids'].unsqueeze(0).cuda(); labels=it['labels'].unsqueeze(0).cuda()
                w=it['weights'].unsqueeze(0).cuda()
                K,ok=_suffix_start(labels[0])
                if not ok: continue
                logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
                sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
                ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
                loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); steps+=1
        peft.eval()
        per={}
        with torch.no_grad():
            for rec,it in zip(picked,items):
                ids=it['input_ids'].unsqueeze(0).cuda(); labels=it['labels'].unsqueeze(0).cuda()
                try: s=score(peft,ids,labels)
                except Exception as e: per[rec['task_id']]={'error':repr(e)[:100]}; continue
                per[rec['task_id']]={'exact':s['exact'],'first_mismatch':s['first_mismatch'],
                                     'nll':s['nll'],'tokens':s['tokens']}
        results[str(ep)]={'optimizer_steps':steps,'per_action':per}
        print(json.dumps({'epochs':ep,'steps':steps,'emitted':sum(1 for v in per.values() if v.get('exact'))}),flush=True)
        del peft,model; torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(results,ensure_ascii=False,indent=1))

if __name__=='__main__': main()
