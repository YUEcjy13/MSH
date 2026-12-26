"""P1-10: p4 consistent — change non-numeric ENTITY values in prefix AND target."""
import json, re, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
from scripts.litvar import code_block
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
QSTR=re.compile(r'"([^"\\]{2,40})"|\'([^\'\\]{2,40})\'')
SNAKE=re.compile(r'^[a-z]+(_[a-z]+)+$')
FMT=re.compile(r'[%{}]')
def entity_values(code):
    vals=[]
    for a,b in QSTR.findall(code):
        s=a or b
        if not re.search(r'\d',s) and not SNAKE.match(s) and not FMT.search(s) and len(s)>=3:
            vals.append(s)
    return sorted(set(vals),key=len,reverse=True)
def variant(v):
    if ' ' in v: return ' '.join(reversed(v.split()))
    return v+'X'
def sub_all(text,m):
    for old in sorted(m,key=len,reverse=True): text=text.replace(old,m[old])
    return text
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
    r=rows[t]; msgs=r['messages']; code=str(msgs[-1].get('content') or ''); vals=entity_values(code_block(code))
    prefix_text=' '.join(str(m.get('content') or '') for m in msgs[:-1])
    vals=[v for v in vals if v in prefix_text]
    if not vals:
        out.append({'state':t,'values':[],'skipped':'no entity value in prefix'}); print(json.dumps(out[-1]),flush=True); continue
    m={v:variant(v) for v in vals}
    pref=[]
    for msg in msgs[:-1]:
        mm=dict(msg); mm['content']=sub_all(str(mm.get('content') or ''),m); pref.append(mm)
    tgt=sub_all(code,m)
    ids,lab=item(pref+[{'role':'assistant','content':tgt}],r); K,ok=_suffix_start(lab[0]); assert ok
    mod=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    mod=PeftModel.from_pretrained(mod,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); mod.eval()
    with torch.no_grad(): s=score(mod,ids,lab)
    del mod; torch.cuda.empty_cache()
    out.append({'state':t,'ell':tab[t]['ell'],'values':vals,'mapping':m,
                'p4c':{'exact':s['exact'],'nll':s['nll'],'first_mismatch':s['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p110_p4_consistent.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p110 done ===')
