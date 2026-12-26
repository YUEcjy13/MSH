"""P1-8: score the 16-step adapter on prefix+target CONSISTENT value variants."""
import json, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.litvar import code_block, target_values, build
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r
def item(msgs,r):
    it=SFTDataset([{'task_id':r['task_id'],'messages':msgs,'assistant_loss':r['assistant_loss']}],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda()
out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']; vals=target_values(code_block(str(msgs[-1].get('content') or '')))
    pref,tgt=build(msgs,vals,5)
    ids,lab=item(pref+[msgs[-1] if False else {'role':'assistant','content':tgt}],r)
    K,ok=_suffix_start(lab[0])
    if not ok:
        out.append({'state':t,'vals':vals,'skipped':'no suffix'}); print(json.dumps(out[-1]),flush=True); continue
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    with torch.no_grad(): s=score(m,ids,lab)
    del m; torch.cuda.empty_cache()
    out.append({'state':t,'ell':tab[t]['ell'],'n_values':len(vals),'variant':{'exact':s['exact'],'nll':s['nll'],'first_mismatch':s['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p18_consistent_variant.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p18 done ===')
