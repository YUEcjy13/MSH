"""P1-1: does more dose make the 3 perturbation-fragile actions survive a perturbed prefix?"""
import argparse, json, copy, torch
from pathlib import Path
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.p1_1_prefix_gen import perturb

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
ap=argparse.ArgumentParser(); ap.add_argument('--states',default='cf6abd2_1,60d0b5b_3,771d8fc_3'); ap.add_argument('--steps',default='32,64')
A=ap.parse_args(); STATES=A.states.split(','); STEPS=[int(x) for x in A.steps.split(',')]

tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r

def items(t):
    r=rows[t]; msgs=r['messages']; target=msgs[-1]['content']
    out={}
    for name,pref in [('orig',msgs[:-1]),('perturbed',[dict(x) for x in msgs[:-1]])]:
        if name=='perturbed': pref[-1]['content']=perturb(pref[-1]['content'])
        rec={'task_id':t,'messages':pref+[{'role':'assistant','content':target}],'assistant_loss':r['assistant_loss']}
        it=SFTDataset([rec],tok,8192)[0]
        out[name]={'ids':it['input_ids'].unsqueeze(0).cuda(),'labels':it['labels'].unsqueeze(0).cuda(),'weights':it['weights'].unsqueeze(0).cuda()}
    return out

for t in STATES:
    its=items(t); tr=its['orig']; K,ok=_suffix_start(tr['labels'][0]); assert ok
    for steps in STEPS:
        m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
        peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
        opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
        ids,labels,w=tr['ids'],tr['labels'],tr['weights']; loss=None
        for _ in range(steps):
            logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
            sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
            ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
            loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        peft.eval(); res={'state':t,'steps':steps,'train_loss':float(loss)}
        with torch.no_grad():
            for name in ['orig','perturbed']:
                s=score(peft,its[name]['ids'],its[name]['labels'])
                res[name]={'exact':s['exact'],'first_mismatch':s['first_mismatch'],'nll':s['nll']}
        print(json.dumps(res),flush=True)
        del peft,m,opt; torch.cuda.empty_cache()
