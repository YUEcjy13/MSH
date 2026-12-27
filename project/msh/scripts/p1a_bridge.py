"""P1-A: score code behind (a) its own prose, (b) fresh theta0 lead, (c) code-conditioned bridge prose."""
import json, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.rescore_own_leadin import split_lead_and_code
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
rows=[json.loads(l) for l in open('runs/b2/s3/per_level_repair_only.jsonl')]
def tail_lp(model,ids,n_prompt):
    T=ids.shape[1]; logits=model(input_ids=ids,logits_to_keep=T-n_prompt+1).logits
    lp=torch.log_softmax(logits[0,:-1].float(),dim=-1); tgt=ids[0,n_prompt:]
    return lp.gather(1,tgt.unsqueeze(1)).squeeze(1)
def score_code(model,prompt_ids,preamble,code):
    target=preamble+code; enc=tok(target,add_special_tokens=False,return_offsets_mapping=True)
    t_ids=torch.tensor([enc['input_ids']],device='cuda'); ids=torch.cat([prompt_ids,t_ids],dim=1)
    with torch.no_grad(): lp=tail_lp(model,ids,int(prompt_ids.shape[1]))
    offs=enc['offset_mapping']; start=len(preamble)
    nll=sum(float(-lp[i]) for i,(s,e) in enumerate(offs) if e>s and s<len(target) and e>start)
    n=sum(1 for s,e in offs if e>s and s<len(target) and e>start)
    return nll,n
out=[]
for r in rows:
    msgs=r['messages']; content=str(msgs[-1].get('content') or ''); lead,code=split_lead_and_code(content)
    if not code: out.append({'task_id':r['task_id'],'skipped':'no code'}); continue
    prefix=msgs[:-1]
    model=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    model=PeftModel.from_pretrained(model,f'{MSH}/project/msh/runs/b2/warmstart_adapter_3seed',is_trainable=False,local_files_only=True).merge_and_unload(); model.eval()
    prompt=tok.apply_chat_template(prefix,add_generation_prompt=True,return_tensors='pt').to('cuda')
    # (b) fresh lead
    with torch.no_grad(): gen=model.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    g=tok.decode(gen[0,prompt.shape[1]:],skip_special_tokens=True); cut=g.find('```python'); fresh=g[:cut] if cut>=0 else g
    # (c) bridge: ask for a preamble conditioned on the code
    instr=('Write a brief first-person preamble (2-3 sentences) that would naturally lead to the '
           'following action, in the same style as your earlier turns. Do not restate the code.\n\n'+code)
    bp=prefix+[{'role':'user','content':instr}]
    prompt2=tok.apply_chat_template(bp,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): gen2=model.generate(prompt2,max_new_tokens=200,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    bridge=tok.decode(gen2[0,prompt2.shape[1]:],skip_special_tokens=True).strip()+('\n' if not g.endswith('\n') else '')
    e={}
    for name,pre in [('paired',lead),('fresh',fresh),('bridge',bridge)]:
        nll,n=score_code(model,prompt,pre,code); e[name]={'ell':nll,'tokens':n,'per_tok':nll/max(n,1)}
    e.update({'task_id':r['task_id'],'level':int(r['task_id'].split('@L')[-1])})
    out.append(e); print(json.dumps(e,ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1a_bridge.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    del model; torch.cuda.empty_cache()
print('=== p1a done ===')
