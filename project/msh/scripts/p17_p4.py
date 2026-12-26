"""P1-7: p4 changes non-numeric literals in the prefix (names / alphabetic strings)."""
import json, re, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
P1=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
STATES=[t for t,v in P1.items() if v['orig']['exact']]
def code_block(content):
    i=content.find('```python'); j=content.rfind('```')
    return content[i:j] if i>=0 and j>i else content

QSTR=re.compile(r'"([^"\\]{2,40})"|\'([^\'\\]{2,40})\'')
NAME=re.compile(r'\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b')

tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r

def literals(code):
    vals=[]
    for a,b in QSTR.findall(code):
        s=a or b
        if re.search(r'[A-Za-z]',s) and not re.search(r'\d',s) and len(s)>=3: vals.append(s)
    return sorted(set(vals),key=len,reverse=True)

def p4_prefix(msgs):
    code=str(msgs[-1].get('content') or ''); vals=literals(code_block(code))
    pref=[dict(x) for x in msgs[:-1]]
    changed=0
    for v in vals:
        new=' '.join(reversed(v.split())) if ' ' in v else v[::-1]
        for m in pref:
            c=str(m.get('content') or '')
            if v in c: m['content']=c.replace(v,new); changed+=1
    if changed==0:
        c=str(pref[-1].get('content') or '')
        def sw(m): return f"{m.group(2)} {m.group(1)}"
        c2=NAME.sub(sw,c)
        if c2!=c: pref[-1]['content']=c2; changed=1
    return pref,changed

def item(msgs,r):
    rec={'task_id':r['task_id'],'messages':msgs,'assistant_loss':r['assistant_loss']}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(),it['labels'].unsqueeze(0).cuda()

out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']
    pf,ch=p4_prefix(msgs)
    if not ch:
        out.append({'state':t,'changed':0,'skipped':'no non-numeric literal found'}); print(json.dumps(out[-1]),flush=True); continue
    recp=pf+[msgs[-1]]
    ids,lab=item(recp,r); K,ok=_suffix_start(lab[0]); assert ok
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    with torch.no_grad(): s4=score(m,ids,lab)
    del m; torch.cuda.empty_cache()
    out.append({'state':t,'ell':tab[t]['ell'],'changed':ch,'literals':literals(code_block(str(msgs[-1].get('content') or '')))[:5],
                'p4':{'exact':s4['exact'],'nll':s4['nll'],'first_mismatch':s4['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p17_p4.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p17 done ===')
