"""P1-9: mask the entity values in the prefix; can the adapter still emit the original action?"""
import json, re, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.litvar import code_block, target_values, NUM, EMAIL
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
def mask_text(s, val):
    if NUM.fullmatch(val):
        return re.sub(r'(?<![\w.])'+re.escape(val)+r'(?![\w.])','0'*len(val),s)
    if EMAIL.fullmatch(val): return s.replace(val,'redacted@example.com')
    return s.replace(val,'X'*len(val))
out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']; vals=target_values(code_block(str(msgs[-1].get('content') or '')))
    pref=[dict(x) for x in msgs[:-1]]; occ={}
    for v in vals:
        c=0
        for m in pref:
            txt=str(m.get('content') or ''); n=txt.count(v)
            if n: m['content']=mask_text(txt,v); c+=n
        occ[v]=c
    if not vals or sum(occ.values())==0:
        out.append({'state':t,'values':vals,'occurrences':occ,'skipped':'value not in prefix'})
        print(json.dumps(out[-1],ensure_ascii=False),flush=True); continue
    ids,lab=item(pref+[msgs[-1]],r); K,ok=_suffix_start(lab[0]); assert ok
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    with torch.no_grad(): s=score(m,ids,lab)
    del m; torch.cuda.empty_cache()
    out.append({'state':t,'ell':tab[t]['ell'],'values':vals,'occurrences':occ,
                'masked':{'exact':s['exact'],'nll':s['nll'],'first_mismatch':s['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p19_value_mask.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p19 done ===')
