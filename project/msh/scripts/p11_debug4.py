import json, torch
from pathlib import Path
from peft import PeftModel, LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
t='h1b6e2f_3'
rows=[json.loads(l) for l in open('runs/b2/s3/per_level_repair_only.jsonl') if l.strip()]
r=[x for x in rows if x['task_id']==t+'@L0'][0]
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
it=SFTDataset([r],tok,8192)[0]
ids=it['input_ids'].unsqueeze(0).cuda(); labels=it['labels'].unsqueeze(0).cuda(); w=it['weights'].unsqueeze(0).cuda()
K,ok=_suffix_start(labels[0]); print('K',K,'ok',ok,'T',ids.shape[1],flush=True)
m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
peft=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
peft.gradient_checkpointing_enable(); peft.enable_input_require_grads(); peft.train()
opt=torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad],lr=1e-4)
for i in range(16):
    logits=peft(input_ids=ids,logits_to_keep=ids.shape[1]-K+1).logits[...,:-1,:]
    sh=labels[:,K:]; mask=sh.ne(-100); tgt=sh.clamp_min(0)
    ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),tgt.reshape(-1),reduction='none').view(tgt.shape)
    loss=(ce*w[:,K:].to(ce.dtype)*mask).sum()/mask.sum().clamp_min(1)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
print('train_loss',float(loss),flush=True)
peft.eval()
with torch.no_grad(): print('in_memory',json.dumps(score(peft,ids,labels)),flush=True)
out='/tmp/p11_adapter_test4'; Path(out).mkdir(parents=True,exist_ok=True); peft.save_pretrained(out)
del peft, m; torch.cuda.empty_cache()
m2=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
m2=PeftModel.from_pretrained(m2,out,is_trainable=False,local_files_only=True); m2.eval()
with torch.no_grad(): print('reloaded',json.dumps(score(m2,ids,labels)),flush=True)
