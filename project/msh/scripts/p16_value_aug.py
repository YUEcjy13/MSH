"""P1-6: value augmentation — resample digits/IDs/emails in the action and prefix."""
import json, re, copy, torch
from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
K_VAR=4; HELD=5; STEPS_PER_VAR=8; CTRL_STEPS=K_VAR*STEPS_PER_VAR

NUM=re.compile(r'(?<![\w.])\d{2,}(?![\w.])')
QSTR=re.compile(r'"([^"\\]{1,40})"|\'([^\'\\]{1,40})\'')
EMAIL=re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+')

def code_block(content):
    i=content.find('```python'); j=content.rfind('```')
    return content[i:j] if i>=0 and j>i else content

def target_values(code):
    vals=set(NUM.findall(code)) | set(EMAIL.findall(code))
    for a,b in QSTR.findall(code):
        s=a or b
        if re.search(r'\d',s): vals.add(s)
    return [v for v in vals if v]

def _sub_text(text, old, new):
    if NUM.fullmatch(old):
        return re.sub(r'(?<![\w.])'+re.escape(old)+r'(?![\w.])', new, text)
    return text.replace(old,new)

def sub_all(text, mapping):
    for old in sorted(mapping, key=len, reverse=True):
        text=_sub_text(text, old, mapping[old])
    return text

def variant_mapping(vals, v):
    m={}
    for x in vals:
        if NUM.fullmatch(x): m[x]=str(int(x)+7*v)
        elif EMAIL.fullmatch(x):
            loc,dom=x.rsplit('@',1); m[x]=f'{loc}v{v}@{dom}'
        else:
            m[x]=re.sub(r'\d+', lambda mm: str(int(mm.group(0))+7*v), x) if re.search(r'\d',x) else x+f'V{v}'
    return m

def build(msgs, vals, v):
    m=variant_mapping(vals,v)
    pref=[]
    for msg in msgs[:-1]:
        mm=dict(msg); mm['content']=sub_all(str(mm.get('content') or ''),m); pref.append(mm)
    tgt=sub_all(str(msgs[-1].get('content') or ''),m)
    return pref,tgt

tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r

def item(pref,tgt,al):
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':tgt}],'assistant_loss':al}
    it=SFTDataset([rec],tok,8192)[0]
    return {'ids':it['input_ids'].unsqueeze(0).cuda(),'labels':it['labels'].unsqueeze(0).cuda(),'weights':it['weights'].unsqueeze(0).cuda()}

def train(it, steps):
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
    opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
    ids,labels,w=it['ids'],it['labels'],it['weights']; K,ok=_suffix_start(labels[0]); assert ok
    loss=None
    for _ in range(steps):
        logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
        sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
        loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    peft.eval(); return peft, float(loss)

out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']; content=str(msgs[-1].get('content') or ''); vals=target_values(code_block(content))
    res={'state':t,'ell':tab[t]['ell'],'n_values':len(vals),'values':vals[:8]}
    if not vals:
        res['skipped']='no numeric/ID/email literals in target'; out.append(res); print(json.dumps(res),flush=True); continue
    # train on 4 variants, 8 steps each
    peft=None; losses=[]
    for v in range(1,K_VAR+1):
        pref,tgt=build(msgs,vals,v); it=item(pref,tgt,r['assistant_loss'])
        if peft is None:
            peft,loss=train(it,STEPS_PER_VAR); losses.append(loss)
        else:
            # continue training same adapter on next variant
            K,ok=_suffix_start(it['labels'][0])
            opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4); peft.train()
            ids,labels,w=it['ids'],it['labels'],it['weights']
            for _ in range(STEPS_PER_VAR):
                logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
                sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
                ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
                loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            losses.append(float(loss)); peft.eval(); del opt
    held_pref,held_tgt=build(msgs,vals,HELD); hit=item(held_pref,held_tgt,r['assistant_loss'])
    with torch.no_grad(): s_aug=score(peft,hit['ids'],hit['labels'])
    res.update({'aug_losses':losses,'held_aug':{'exact':s_aug['exact'],'nll':s_aug['nll'],'first_mismatch':s_aug['first_mismatch']}})
    del peft; torch.cuda.empty_cache()
    # control: same total steps on the original row
    ctrl=item(msgs[:-1],content,r["assistant_loss"])
    peft,_=train(ctrl,CTRL_STEPS)
    with torch.no_grad(): s_ctrl=score(peft,hit['ids'],hit['labels'])
    res['held_ctrl']={'exact':s_ctrl['exact'],'nll':s_ctrl['nll'],'first_mismatch':s_ctrl['first_mismatch']}
    del peft; torch.cuda.empty_cache()
    out.append(res); print(json.dumps(res,ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p16_value_aug.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p16 done ===')
