import json
from transformers import AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True)
probe=json.load(open('runs/b2/s3/p1c60_probe.json'))['theta0']
rows={r['task_id']:r for r in (json.loads(l) for l in open('runs/b2/s3/p1c60_candidates.jsonl'))}
out={}
for tid,pr in probe.items():
    r=rows[tid]; it=SFTDataset([{'task_id':tid,'messages':r['messages'],'assistant_loss':r['assistant_loss']}],tok,8192)[0]
    lab=it['labels']; K,ok=_suffix_start(lab)
    ids=[int(x) for x in lab[K:] if int(x)!=-100]; toks=[tok.decode([i]) for i in ids]; lps=[-x for x in pr['logprobs']]
    text=''.join(toks); offs=[]; p=0
    for t in toks: offs.append(p); p+=len(t)
    f=text.find('```'); l=text.rfind('```')
    def mass(a,b): return round(sum(lp for s,lp in zip(offs,lps) if s>=a and s<b),3)
    code=mass(f,l+3) if f>=0 and l>f else None
    out[tid]={'ell':round(sum(lps),3),'code_ell':code,'pre':mass(0,f) if f>=0 else round(sum(lps),3),
              'has_fence':f>=0,'tasks':tid.split('@')[0]}
print(json.dumps({'n':len(out),'with_fence':sum(1 for v in out.values() if v['has_fence']),
                  'code_le_691':sum(1 for v in out.values() if v['code_ell'] is not None and v['code_ell']<=6.91),
                  'code_min':min(v['code_ell'] for v in out.values() if v['code_ell'] is not None),
                  'code_median':sorted(v['code_ell'] for v in out.values() if v['code_ell'] is not None)[len(out)//2]}))
for k,v in sorted(out.items(),key=lambda x:(x[1]['code_ell'] if x[1]['code_ell'] is not None else 1e9)):
    print(f"{k:20s} ell={v['ell']:8.2f} code={v['code_ell'] if v['code_ell'] is not None else -1:8.2f} pre={v['pre']:8.2f}")
json.dump(out,open('runs/b2/s3/p1c60_fence_split.json','w'),ensure_ascii=False,indent=1)
