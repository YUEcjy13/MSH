"""P0-B cell 4a: replace the prose preamble with theta0's fresh lead, keep code, measure EMISSION."""
import json, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start, score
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
def code_block(c):
    i=c.find('```python'); j=c.rfind('```'); return c[i:] if i>=0 else c
def build_record(pref, lead, code, al):
    content=lead+code
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],
         'assistant_loss':[{'message_index':len(pref),'mode':'full','spans':[(len(lead),len(content))]}]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(), it['labels'].unsqueeze(0).cuda()
def item(pref, content, al, spans=None):
    e={'message_index':len(pref),'mode':'full'}
    if spans: e['spans']=spans
    rec={'task_id':'x','messages':pref+[{'role':'assistant','content':content}],'assistant_loss':[e]}
    it=SFTDataset([rec],tok,8192)[0]
    return it['input_ids'].unsqueeze(0).cuda(), it['labels'].unsqueeze(0).cuda()
out=[]
for t in STATES:
    r=rows[t]; msgs=r['messages']; orig=str(msgs[-1].get('content') or ''); code=code_block(orig)
    pref=[dict(x) for x in msgs[:-1]]
    # ① original prefix + original code
    it0=SFTDataset([r],tok,8192)[0]
    ids,lab=it0['input_ids'].unsqueeze(0).cuda(), it0['labels'].unsqueeze(0).cuda()
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    with torch.no_grad(): s1=score(m,ids,lab)
    del m; torch.cuda.empty_cache()
    # fresh lead from merged theta0
    th=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); th.eval()
    prompt=tok.apply_chat_template(pref,add_generation_prompt=True,return_tensors='pt').to('cuda')
    with torch.no_grad():
        gen=th.generate(prompt,max_new_tokens=400,do_sample=False,pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gtext=tok.decode(gen[0,prompt.shape[1]:],skip_special_tokens=True)
    cut=gtext.find('```python'); lead=gtext[:cut] if cut>=0 else gtext
    del th; torch.cuda.empty_cache()
    ids2,lab2=item(pref, lead+code, r['assistant_loss'], spans=[(len(lead),len(lead)+len(code))])
    m=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=PeftModel.from_pretrained(m,f'runs/b2/s3/p1b/main/{t}',is_trainable=False,local_files_only=True); m.eval()
    with torch.no_grad(): s4=score(m,ids2,lab2)
    del m; torch.cuda.empty_cache()
    out.append({'state':t,'ell':tab[t]['ell'],'fence':cut>=0,'lead_tokens':len(lead.split()),
                'orig':{'exact':s1['exact'],'nll':s1['nll']},
                'fresh_lead':{'exact':s4['exact'],'nll':s4['nll'],'first_mismatch':s4['first_mismatch']}})
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
    Path('runs/b2/s3/p0b_fresh_lead.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('=== p0b4a done ===')
