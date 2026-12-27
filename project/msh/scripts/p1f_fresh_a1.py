"""P1-F: cell 4a (fresh preamble) on the same 28 A1 actions as the 2x4 main figure."""
import json, torch
from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
ids=json.load(open('runs/b2/s3/p1e_ids.json'))
rows={r['task_id']:r for r in (json.loads(l) for l in open('runs/b2/s3/a1_candidates.jsonl')) if r['task_id'] in set(ids)}
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def cb(c):
    i=c.find('```python'); return c[i:] if i>=0 else c
def item(pref,pre,code,al):
    content=pre+code
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],
         'assistant_loss':[{'message_index':len(pref),'mode':'full','spans':[(len(pre),len(content))]}]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda(),it['weights'].unsqueeze(0).cuda()
def train(tr):
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
    opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
    ids,labels,w=tr; K,ok=_suffix_start(labels[0]); assert ok
    for _ in range(8):
        logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
        sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
        loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    peft.eval(); return peft
out=[]
for tid,r in rows.items():
    msgs=r['messages']; pref=[dict(x) for x in msgs[:-1]]; content=str(msgs[-1].get('content') or ''); code=cb(content)
    th=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); th.eval()
    prompt=tok.apply_chat_template(pref,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): g=th.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gt=tok.decode(g[0,prompt.shape[1]:],skip_special_tokens=True); cut=gt.find('```python'); fresh=gt[:cut] if cut>=0 else gt
    del th; torch.cuda.empty_cache()
    rec=SFTDataset([r],tok,8192)[0]; tr=(rec['input_ids'].unsqueeze(0).cuda(),rec['labels'].unsqueeze(0).cuda(),rec['weights'].unsqueeze(0).cuda())
    peft=train(tr)
    ids,lab,_=item(pref,fresh,code,r['assistant_loss'])
    with torch.no_grad(): s=score(peft,ids,lab)
    out.append({'id':tid,'fresh':{'exact':s['exact'],'nll':s['nll']}})
    print(json.dumps(out[-1]),flush=True)
    Path('runs/b2/s3/p1f_fresh_a1.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    del peft; torch.cuda.empty_cache()
print('=== p1f done ===')
