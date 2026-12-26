"""P1-5: dose x generalization surface for the 13 memorized states, three perturbations."""
import json, re, torch
from pathlib import Path
from peft import PeftModel, LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.p1_1_prefix_gen import perturb

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
DOSES=[16,32,64]

def pert_digits(s):
    return re.sub(r"\b\d{3,}\b", lambda m: str(int(m.group(0))+7), s)
def pert_email(s): return s.replace('@gmail.com','@example.org')
def variants(msgs):
    base=[dict(x) for x in msgs[:-1]]
    out={'orig':base}
    def mk(fn):
        p=[dict(x) for x in base]; p[-1]['content']=fn(p[-1]['content']); return p
    p1=[dict(x) for x in base]; p1[-1]['content']=perturb(p1[-1]['content'])
    out['p1']=p1
    out['p2']=mk(pert_digits)
    out['p3']=mk(lambda s: s+'\n\n[note] The session was refreshed; re-check the current values before acting.')
    return out

tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r

def items(t):
    r=rows[t]; msgs=r['messages']; target=msgs[-1]['content']; out={}
    for name,pref in variants(msgs).items():
        rec={'task_id':t,'messages':pref+[{'role':'assistant','content':target}],'assistant_loss':r['assistant_loss']}
        it=SFTDataset([rec],tok,8192)[0]
        out[name]={'ids':it['input_ids'].unsqueeze(0).cuda(),'labels':it['labels'].unsqueeze(0).cuda()}
    return out

out=[]
for t in STATES:
    its=items(t); K,ok=_suffix_start(its['orig']['labels'][0]); assert ok
    for dose in DOSES:
        if dose==16:
            m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
            m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
            loss=None
            peft=m
        else:
            m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
            peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
                target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
            peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
            opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
            ids=its['orig']['ids']; labels=its['orig']['labels']
            r0=rows[t]; w=SFTDataset([{'task_id':t,'messages':r0['messages'],'assistant_loss':r0['assistant_loss']}],tok,8192)[0]['weights'].unsqueeze(0).cuda()
            loss=None
            for _ in range(dose):
                logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
                sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
                ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
                loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            peft.eval()
        res={'state':t,'ell':tab[t]['ell'],'dose':dose,'train_loss':None if loss is None else float(loss)}
        with torch.no_grad():
            for name,v in its.items():
                s=score(peft,v['ids'],v['labels'])
                res[name]={'exact':s['exact'],'first_mismatch':s['first_mismatch'],'nll':s['nll']}
        out.append(res); print(json.dumps(res),flush=True)
        Path('runs/b2/s3/p15_surface.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
        del peft,m; torch.cuda.empty_cache()
print('=== p15 done ===')
