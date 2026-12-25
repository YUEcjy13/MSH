"""P1-1: does a memorized action survive a perturbed prefix?"""
import argparse, json, re
from pathlib import Path
import torch

def perturb(text: str) -> str:
    # change concrete digits/emails in the last observation, then add a neutral line
    t = re.sub(r"\b\d{3,}\b", lambda m: str(int(m.group(0)) + 7), text)
    t = t.replace("@gmail.com", "@example.org")
    return t + "\n\n[note] The session was refreshed; re-check the current values before acting."

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True); ap.add_argument('--mapping',required=True)
    ap.add_argument('--levels',required=True)
    ap.add_argument('--base',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--max-length',type=int,default=8192)
    a=ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.train_sft import SFTDataset
    from scripts.internalize_probe import _suffix_start, score

    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    m=json.load(open(a.mapping))
    allr=[json.loads(l) for l in open(a.data) if l.strip()]
    tab={x['task_id']:x for x in json.load(open(a.levels)) if x.get('chosen')}
    rows={}
    for r in allr:
        t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
        if t in tab and int(tab[t]['level'])==lv: rows[t]=r
    out={}
    for t in sorted(m):
        r=rows.get(t)
        if not r: continue
        msgs=r['messages']; target=msgs[-1]['content']
        variants={'orig':msgs[:-1]}
        pm=[dict(x) for x in msgs[:-1]]
        pm[-1]['content']=perturb(pm[-1]['content'])
        variants['perturbed']=pm
        model=AutoModelForCausalLM.from_pretrained(a.base,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
        model=PeftModel.from_pretrained(model,m[t]['main'],is_trainable=False,local_files_only=True); model.eval()
        per={}
        for name,prefix in variants.items():
            rec={'task_id':t,'messages':prefix+[{'role':'assistant','content':target}],
                 'assistant_loss':[{'message_index':len(prefix),'mode':'full'}]}
            ds=SFTDataset([rec],tok,a.max_length); it=ds[0]
            ids=it['input_ids'].unsqueeze(0).cuda(); labels=it['labels'].unsqueeze(0).cuda()
            try:
                with torch.no_grad(): s=score(model,ids,labels)
                per[name]={'exact':s['exact'],'first_mismatch':s['first_mismatch'],'nll':s['nll']}
            except Exception as e: per[name]={'error':repr(e)[:120]}
        out[t]=per
        print(json.dumps({t:per}),flush=True)
        del model; torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))

if __name__=='__main__': main()
