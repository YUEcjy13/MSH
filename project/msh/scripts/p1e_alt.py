"""P1-E cell 4b: alternate rollout prefix + original target, 8-step adapter emission."""
import json, torch
from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.litvar import code_block, target_values
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
ids=set(json.load(open('runs/b2/s3/p1e_ids.json')))
rows={r['task_id']:r for r in (json.loads(l) for l in open('runs/b2/s3/a1_candidates.jsonl')) if r['task_id'] in ids}
alts={r['id']:r for r in json.load(open('runs/b2/s3/p1e_alt_prefix.json')) if 'messages' in r}
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def item(msgs,al):
    e={'message_index':len(msgs)-1,'mode':al.get('mode','full')}
    rec={'task_id':'x','messages':msgs,'assistant_loss':[e]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda()
def train(rec):
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
    opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
    ids=rec['input_ids'].unsqueeze(0).cuda(); labels=rec['labels'].unsqueeze(0).cuda(); w=rec['weights'].unsqueeze(0).cuda()
    K,ok=_suffix_start(labels[0]); assert ok
    for _ in range(8):
        logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
        sh=labels[:,K:]; mask=sh.ne(-100); tg=sh.clamp_min(0)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tg.reshape(-1),reduction='none').view(tg.shape)
        loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    peft.eval(); return peft
out=[]
for tid,r in rows.items():
    alt=alts.get(tid)
    if not alt: out.append({'id':tid,'error':'no alt'}); continue
    vals=target_values(code_block(str(r['messages'][-1].get('content') or '')))
    txt=' '.join(str(m.get('content') or '') for m in alt['messages'])
    cons=all(v in txt for v in vals)
    rec=SFTDataset([r],tok,8192)[0]; peft=train(rec)
    ids,lab=item(alt['messages']+[r['messages'][-1]],r['assistant_loss'][0])
    with torch.no_grad(): s=score(peft,ids,lab)
    out.append({'id':tid,'seed':alt['seed'],'k':alt['k'],'consistent':cons,'alt':{'exact':s['exact'],'nll':s['nll'],'first_mismatch':s['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p1e_alt.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    del peft; torch.cuda.empty_cache()
print('=== p1e alt done ===')
