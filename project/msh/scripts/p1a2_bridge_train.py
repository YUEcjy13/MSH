"""P1-A2: at B=4 steps, compare memorization and fresh-preamble transfer for teacher/fresh/bridge preambles."""
import json, torch
from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
rows=[json.loads(l) for l in open('runs/b2/s3/per_level_repair_only.jsonl')]
rows=[r for r in rows if r['task_id'].endswith('@L4')]
def code_block(c):
    i=c.find('```python'); return c[i:] if i>=0 else c
def item(pref,pre,code,al):
    content=pre+code
    e={'message_index':len(pref),'mode':'full','spans':[(len(pre),len(content))]}
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],'assistant_loss':[e]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda(),it['weights'].unsqueeze(0).cuda()
def train(it,steps=4):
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
out=[]
for r in rows:
    msgs=r['messages']; pref=[dict(x) for x in msgs[:-1]]; content=str(msgs[-1].get('content') or ''); code=code_block(content)
    lead=content[:content.find('```python')] if '```python' in content else ''
    th=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); th.eval()
    prompt=tok.apply_chat_template(pref,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): g=th.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gt=tok.decode(g[0,prompt.shape[1]:],skip_special_tokens=True); cut=gt.find('```python'); fresh=gt[:cut] if cut>=0 else gt
    instr=('Write a brief first-person preamble (2-3 sentences) that would naturally lead to the following action, in the same style as your earlier turns. Do not restate the code.\n\n'+code)
    bp=pref+[{'role':'user','content':instr}]
    p2=tok.apply_chat_template(bp,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): g2=th.generate(p2,max_new_tokens=200,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    bridge=tok.decode(g2[0,p2.shape[1]:],skip_special_tokens=True).strip()+'\n'
    del th; torch.cuda.empty_cache()
    res={'task_id':r['task_id'],'ell':json.load(open('runs/b2/s3/per_level_ell_table.json')) and None}
    for name,pre in [('teacher',lead),('fresh',fresh),('bridge',bridge)]:
        it=item(pref,pre,code,r['assistant_loss']); peft=train(it)
        # memorization on same condition
        ids,lab,_=item(pref,pre,code,r['assistant_loss'])
        with torch.no_grad(): sm=score(peft,ids,lab)
        # transfer: fresh preamble, same code
        ids2,lab2,_=item(pref,fresh,code,r['assistant_loss'])
        with torch.no_grad(): st=score(peft,ids2,lab2)
        res[name]={'mem_exact':sm['exact'],'mem_nll':sm['nll'],'transfer_exact':st['exact'],'transfer_nll':st['nll']}
        del peft; torch.cuda.empty_cache()
    out.append(res); print(json.dumps(res,ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1a2_bridge_train.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p1a2 done ===')
