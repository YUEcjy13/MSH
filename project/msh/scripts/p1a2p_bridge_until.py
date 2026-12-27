"""P1-A2': train each (action, preamble condition) until it emits exactly (cap 64), then test fresh-preamble transfer."""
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
def cb(c):
    i=c.find('```python'); return c[i:] if i>=0 else c
def item(pref,pre,code,al):
    content=pre+code
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],
         'assistant_loss':[{'message_index':len(pref),'mode':'full','spans':[(len(pre),len(content))]}]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda(),it['weights'].unsqueeze(0).cuda()
out=[]
for r in rows:
    msgs=r['messages']; pref=[dict(x) for x in msgs[:-1]]; content=str(msgs[-1].get('content') or ''); code=cb(content)
    lead=content[:content.find('```python')] if '```python' in content else ''
    th=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); th.eval()
    prompt=tok.apply_chat_template(pref,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): g=th.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gt=tok.decode(g[0,prompt.shape[1]:],skip_special_tokens=True); cut=gt.find('```python'); fresh=gt[:cut] if cut>=0 else gt
    instr=('Write a brief first-person preamble (2-3 sentences) that would naturally lead to the following action, in the same style as your earlier turns. Do not restate the code.\n\n'+code)
    p2=tok.apply_chat_template(pref+[{'role':'user','content':instr}],add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): g2=th.generate(p2,max_new_tokens=200,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    bridge=tok.decode(g2[0,p2.shape[1]:],skip_special_tokens=True).strip()+'\n'
    del th; torch.cuda.empty_cache()
    res={'task_id':r['task_id']}
    for name,pre in [('teacher',lead),('fresh',fresh),('bridge',bridge)]:
        tr=item(pref,pre,code,r['assistant_loss'])
        m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
        peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
        opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
        ids,labels,w=tr; K,ok=_suffix_start(labels[0]); assert ok
        steps_to_mem=None
        for step in range(1,65):
            logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
            sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
            ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
            loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            if step%4==0 or step==1:
                peft.eval()
                with torch.no_grad(): s=score(peft,ids,labels)
                peft.train()
                if s['exact']:
                    steps_to_mem=step; break
        peft.eval()
        idsf,labf,_=item(pref,fresh,code,r['assistant_loss'])
        with torch.no_grad(): st=score(peft,idsf,labf)
        res[name]={'steps_to_mem':steps_to_mem,'memorized':steps_to_mem is not None,
                   'transfer_exact':st['exact'],'transfer_nll':st['nll']}
        del peft; torch.cuda.empty_cache()
    out.append(res); print(json.dumps(res,ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1a2p_bridge_until.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p1a2p done ===')
