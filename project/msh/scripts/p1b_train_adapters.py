"""P1-b step 1: train one 16-step LoRA per repaired state (and a wrong-action control)."""
import argparse, json
from pathlib import Path
import torch

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True); ap.add_argument('--levels',required=True)
    ap.add_argument('--base',required=True); ap.add_argument('--theta0',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--steps',type=int,default=16)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--max-length',type=int,default=8192)
    a=ap.parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.train_sft import SFTDataset
    from scripts.internalize_probe import _suffix_start

    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    rows=[json.loads(l) for l in open(a.data) if l.strip()]
    tab={x['task_id']:x for x in json.load(open(a.levels)) if x.get('chosen')}
    pick={}
    for r in rows:
        t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
        if t in tab and int(tab[t]['level'])==lv: pick[t]=r
    tasks=sorted(pick); print(json.dumps({'n_tasks':len(tasks)}),flush=True)

    base=AutoModelForCausalLM.from_pretrained(a.base,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    base=PeftModel.from_pretrained(base,a.theta0,is_trainable=False,local_files_only=True)
    base=base.merge_and_unload()

    def train_one(rec, outdir):
        ds=SFTDataset([rec],tok,a.max_length); it=ds[0]
        ids=it['input_ids'].unsqueeze(0).cuda(); labels=it['labels'].unsqueeze(0).cuda()
        w=it['weights'].unsqueeze(0).cuda()
        K,ok=_suffix_start(labels[0]); assert ok,(rec['task_id'],K)
        import copy
        model=copy.deepcopy(base)
        peft=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
        opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=a.lr)
        for _ in range(a.steps):
            logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
            sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
            ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
            loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        peft.eval(); Path(outdir).mkdir(parents=True,exist_ok=True); peft.save_pretrained(outdir)
        return float(loss)

    out=Path(a.out); mapping={}
    for i,t in enumerate(tasks):
        j=tasks[(i+1)%len(tasks)]
        lm=train_one(pick[t],out/'main'/t)
        lc=train_one(pick[j],out/'control'/t)
        mapping[t]={'main':str(out/'main'/t),'control':str(out/'control'/t),
                    'control_action_from':j,'final_loss_main':lm,'final_loss_control':lc}
        print(json.dumps({t:mapping[t]}),flush=True)
    (out/'mapping.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=1))
    print(json.dumps({'done':len(mapping)}),flush=True)

if __name__=='__main__': main()
