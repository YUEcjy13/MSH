"""P1-E: 2x4 cells on 28 A1 actions with values: orig / new-values / masked / alternate rollout prefix."""
import json, glob, re, torch
from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.litvar import code_block, target_values, build
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
ids=set(json.load(open('runs/b2/s3/p1e_ids.json')))
rows={r['task_id']:r for r in (json.loads(l) for l in open('runs/b2/s3/a1_candidates.jsonl')) if r['task_id'] in ids}
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def item(msgs,al,spans=None):
    e={'message_index':len(msgs)-1,'mode':'full'}
    if spans: e['spans']=spans
    rec={'task_id':'x','messages':msgs,'assistant_loss':[e]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda()
def train(it,steps=8):
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
    opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
    ids,labels,w=it; K,ok=_suffix_start(labels[0]); assert ok
    for _ in range(steps):
        logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
        sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
        loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    peft.eval(); return peft
def mask_text(s,val):
    from scripts.litvar import NUM,EMAIL
    if NUM.fullmatch(val): return re.sub(r'(?<![\w.])'+re.escape(val)+r'(?![\w.])','0'*len(val),s)
    if EMAIL.fullmatch(val): return s.replace(val,'redacted@example.org')
    return s.replace(val,'X'*len(val))
out=[]
for tid,r in rows.items():
    msgs=r['messages']; pref=msgs[:-1]; content=str(msgs[-1].get('content') or ''); vals=target_values(code_block(content))
    al=r['assistant_loss'][0]; mode=al.get('mode')
    rec=SFTDataset([r],tok,8192)[0]
    peft=train((rec['input_ids'].unsqueeze(0).cuda(),rec['labels'].unsqueeze(0).cuda(),rec['weights'].unsqueeze(0).cuda()))
    res={'id':tid,'values':vals}
    # (1) orig
    ids,lab=item(msgs,al)
    with torch.no_grad(): res['orig']=score(peft,ids,lab)
    # (2) consistent new values (v5)
    p2,t2=build(msgs,vals,5); ids,lab=item(p2+[{'role':'assistant','content':t2}],al)
    with torch.no_grad(): res['newval']=score(peft,ids,lab)
    # (3) mask values in prefix, target original
    p3=[]
    for m in pref:
        c=str(m.get('content') or '')
        for v in vals: c=mask_text(c,v)
        mm=dict(m); mm['content']=c; p3.append(mm)
    ids,lab=item(p3+[msgs[-1]],al)
    with torch.no_grad(): res['masked']=score(peft,ids,lab)
    # (4b) alternate rollout prefix, target original
    task=tid.split('@')[0]; k=int((r.get('meta') or {}).get('k_star',-1)); alt=None
    for seed in (101,102,103):
        fs=glob.glob(f'runs/b2/warmstart_rollout_s{seed}/{task}.json')
        if fs:
            j=json.load(open(fs[0]))
            if len(j.get('steps',[]))>=k: alt=(seed,j); break
    if alt and k>=0:
        try:
            from scripts.export_sft import _initial_messages
            init=_initial_messages(task,alt[0],40); ms=[dict(m) for m in init]
            for s in alt[1]['steps'][:k]:
                ms.append({'role':'assistant','content':s.get('assistant','')+'\n\n'})
                ms.append({'role':'user','content':'Output:\n```\n'+str(s.get('output',''))+'\n```\n\n'})
            ids,lab=item(ms+[msgs[-1]],al)
            with torch.no_grad(): res['alt_prefix']=score(peft,ids,lab)
            txt=' '.join(str(m.get('content') or '') for m in ms)
            res['alt_consistent']=all(v in txt for v in vals)
        except Exception as e: res['alt_error']=repr(e)[:120]
    out.append(res); print(json.dumps({k:v for k,v in res.items() if k in ('id','orig','newval','masked','alt_prefix','alt_consistent')},ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1e_2x4.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    del peft; torch.cuda.empty_cache()
print('=== p1e done ===')
