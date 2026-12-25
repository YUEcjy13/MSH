import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=json.load(open('runs/b2/s3/p1b/mapping.json'))
rows={json.loads(l)['task_id'].split('@')[0]: json.loads(l) for l in open('runs/b2/s3/per_level_repair_only.jsonl')}
for t in ['h1b6e2f_3','9a1c4e2_3','82e2fac_1']:
    r=rows[t]; msgs=r['messages']
    rec={'task_id':t,'messages':msgs,'assistant_loss':r['assistant_loss']}
    ds=SFTDataset([rec],tok,8192); it=ds[0]; labels=it['labels']; K,ok=_suffix_start(labels)
    model=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); model=PeftModel.from_pretrained(model,f'{MSH}/project/msh/runs/b2/warmstart_adapter_3seed',is_trainable=False,local_files_only=True).merge_and_unload()
    model=PeftModel.from_pretrained(model,m[t]['main'],is_trainable=False,local_files_only=True); model.eval()
    ids=it['input_ids'].unsqueeze(0).cuda(); lab=labels.unsqueeze(0).cuda()
    with torch.no_grad(): s=score(model,ids,lab)
    print(json.dumps({t:{'T':len(labels),'K':K,'ok':ok,'sup':int(labels.ne(-100).sum()),'score':s,
                         'level':r['task_id'],'loss_meta':m[t].get('final_loss_main')}}),flush=True)
    del model; torch.cuda.empty_cache()
