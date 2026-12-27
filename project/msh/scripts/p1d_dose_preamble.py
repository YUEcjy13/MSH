"""P1-D: do 32/64 steps rescue fresh-preamble emission? And bridge-preamble emission at 16/32/64."""
import json, torch
from pathlib import Path
from peft import PeftModel, LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
FAILED=['5e3a9d2_6','60d0b5b_2','771d8fc_3','82e2fac_1','b0a8eae_1','cf6abd2_1','f8c2e5b_6']
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r
def code_block(c):
    i=c.find('```python'); return c[i:] if i>=0 else c
def item(pref,content,al,spans=None):
    e={'message_index':len(pref),'mode':'full'}
    if spans: e['spans']=spans
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],'assistant_loss':[e]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda()
def train_adapter(it,steps):
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
    opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
    ids,labels,w=it['ids'],it['labels'],it['weights']; K,ok=_suffix_start(labels[0]); assert ok
    for _ in range(steps):
        logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
        sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
        loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    peft.eval(); return peft
out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']; orig=str(msgs[-1].get('content') or ''); code=code_block(orig); pref=[dict(x) for x in msgs[:-1]]
    th=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); th.eval()
    prompt=tok.apply_chat_template(pref,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): gen=th.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    g=tok.decode(gen[0,prompt.shape[1]:],skip_special_tokens=True); cut=g.find('```python'); fresh=g[:cut] if cut>=0 else g
    instr=('Write a brief first-person preamble (2-3 sentences) that would naturally lead to the following action, in the same style as your earlier turns. Do not restate the code.\n\n'+code)
    bp=pref+[{'role':'user','content':instr}]
    p2=tok.apply_chat_template(bp,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): gen2=th.generate(p2,max_new_tokens=200,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    bridge=tok.decode(gen2[0,p2.shape[1]:],skip_special_tokens=True).strip()+'\n'
    del th; torch.cuda.empty_cache()
    # 16-step adapter
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    res={'state':t,'ell':tab[t]['ell'],'failed_fresh':t in FAILED}
    for name,pre in [('fresh',fresh),('bridge',bridge)]:
        ids,lab=item(pref,pre+code,r['assistant_loss'],spans=[(len(pre),len(pre)+len(code))])
        with torch.no_grad(): s=score(m,ids,lab)
        res[f'{name}_16']={'exact':s['exact'],'nll':s['nll']}
    del m; torch.cuda.empty_cache()
    if t in FAILED:
        rec=SFTDataset([r],tok,8192)[0]; tr={'ids':rec['input_ids'].unsqueeze(0).cuda(),'labels':rec['labels'].unsqueeze(0).cuda(),'weights':rec['weights'].unsqueeze(0).cuda()}
        for dose in (32,64):
            peft=train_adapter(tr,dose)
            for name,pre in [('fresh',fresh),('bridge',bridge)]:
                ids,lab=item(pref,pre+code,r['assistant_loss'],spans=[(len(pre),len(pre)+len(code))])
                with torch.no_grad(): s=score(peft,ids,lab)
                res[f'{name}_{dose}']={'exact':s['exact'],'nll':s['nll']}
            del peft; torch.cuda.empty_cache()
    out.append(res); print(json.dumps(res,ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1d_dose_preamble.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p1d done ===')
