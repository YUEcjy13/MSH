"""P0-5: which tokens carry the ell of the 7 self-sampled actions (E51)."""
import json, re
from pathlib import Path
from transformers import AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True)
probe=json.load(open('runs/b2/s3/p1c_probe.json'))['theta0']
rows={r['task_id']:r for r in (json.loads(l) for l in open('runs/b2/s3/p1c_candidates.jsonl'))}
res={}
for tid,pr in probe.items():
    r=rows[tid]; rec={'task_id':tid,'messages':r['messages'],'assistant_loss':r['assistant_loss']}
    it=SFTDataset([rec],tok,8192)[0]; labels=it['labels']; K,ok=_suffix_start(labels)
    ids=[int(x) for x in labels[K:] if int(x)!=-100]
    lps=pr['logprobs']
    if len(ids)!=len(lps): print('MISMATCH',tid,len(ids),len(lps))
    toks=[tok.decode([i]) for i in ids]
    text=''.join(toks)
    # character offsets of each token in the assembled text
    offs=[]; pos=0
    for t in toks: offs.append(pos); pos+=len(t)
    def cls(i):
        t=toks[i]; s=offs[i]; e=s+len(t)
        if '```' in text[max(0,s-3):e+3]: return 'fence'
        # inside a quoted string: count unescaped quotes before position on the same line
        line=text.rfind('\n',0,s)+1
        seg=text[line:s]
        if seg.count('"')%2==1: return 'string'
        m=re.match(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*$', seg) if False else None
        ident=re.match(r'[A-Za-z_][A-Za-z0-9_]*$',t.strip())
        after=text[e:e+40].lstrip()
        if ident and after.startswith('('): return 'api_name'
        before=text[max(line,s-40):s]
        if ident and after.startswith('='): return 'arg_name'
        if re.match(r'^[0-9]+$',t.strip()) or re.match(r'^[A-Za-z0-9_.@-]+$',t.strip()) and ('=' in before[-3:] or '"' in before[-3:]): return 'value'
        return 'other'
    agg={}; top=[]
    for i,(t,lp) in enumerate(zip(toks,lps)):
        c=cls(i); agg[c]=agg.get(c,0.0)-lp   # store positive nll mass
        top.append((-lp,t,c,i))
    top.sort(key=lambda x:-x[0])
    tot=sum(-x for x in lps)
    srt=sorted((-x for x in lps),reverse=True)
    k50=next((i+1 for i in range(len(srt)) if sum(srt[:i+1])>=0.5*tot),len(srt))
    res[tid]={'ell':round(tot,2),'tokens':len(lps),
              'by_class':{k:round(v,2) for k,v in sorted(agg.items(),key=lambda x:-x[1])},
              'share':{k:round(v/max(tot,1e-9),3) for k,v in sorted(agg.items(),key=lambda x:-x[1])},
              'top5pct_share':round(sum(srt[:max(1,len(srt)//20)])/tot,3),
              'k_for_50pct':k50,'n_tokens_nll_ge1':sum(1 for x in srt if x>=1.0),
              'top':[{'nll':round(x,2),'tok':t,'cls':c} for x,t,c,i in top[:8]]}
    print(json.dumps({tid:res[tid]},ensure_ascii=False),flush=True)
Path('runs/b2/s3/p05_token_sources.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
