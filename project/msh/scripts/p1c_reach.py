"""P1-C: reach re-measure on overfed main_<t> adapters with an alternate rollout prefix."""
import argparse, glob, json, re
from msh.agent import extract_code
from msh.students import student
def key_apis(code):
    return sorted(set(re.findall(r'apis\.[A-Za-z0-9_.]+\(', code)))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='runs/b2/s3/p1c_reach.json')
    ap.add_argument('--samples',type=int,default=2); ap.add_argument('--max-steps',type=int,default=1)
    a=ap.parse_args()
    from scripts.export_sft import _initial_messages
    tab=[x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')]
    rows={}
    for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
        r=json.loads(l); rows[r['task_id']]=r
    out=[]
    for x in tab:
        t=x['task_id']; pid=x['probe_id']; r=rows.get(pid)
        if not r: continue
        k=int(r['meta']['msh_k_star']); ref=str(r['messages'][-1].get('content') or '')
        keys=key_apis(ref)
        alt=None
        for seed in (101,102,103,104):
            fs=glob.glob(f"runs/b2/warmstart_rollout_s{seed}/{t}.json")
            if not fs: continue
            j=json.load(open(fs[0]))
            if len(j.get('steps',[]))>=k: alt=(seed,j); break
        if alt is None:
            out.append({'state':t,'skipped':'no alternate prefix'}); print(json.dumps(out[-1]),flush=True); continue
        seed,j=alt
        try:
            init=_initial_messages(t,seed,a.max_steps)
        except Exception as e:
            out.append({'state':t,'skipped':f'init error {e!r}'[:120]}); print(json.dumps(out[-1]),flush=True); continue
        msgs=[dict(m) for m in init]
        for s in j['steps'][:k]:
            msgs.append({'role':'assistant','content':s.get('assistant','')+'\n\n'})
            msgs.append({'role':'user','content':'Output:\n```\n'+str(s.get('output',''))+'\n```\n\n'})
        hits=[]; gens=[]
        pol,_=student(backend='vllm',model_name=f'main_{t}',seed=7)
        for _ in range(a.samples):
            try:
                po=pol([dict(m) for m in msgs])
            except Exception as e:
                hits.append(None); gens.append(''); continue
            code,_=extract_code(getattr(po,'content','') or '')
            gens.append(code[:400])
            hits.append(any(kk.rstrip('(') in code for kk in keys) if keys else None)
        out.append({'state':t,'k':k,'alt_seed':seed,'n_alt_steps':len(j['steps']),'key_apis':keys,
                    'hits':hits,'hit_rate':(sum(1 for h in hits if h)/len(hits) if hits else None),'gens':gens})
        print(json.dumps({kk:out[-1][kk] for kk in ('state','k','alt_seed','key_apis','hits','hit_rate')}),flush=True)
        open(a.out,'w').write(json.dumps(out,ensure_ascii=False,indent=1))
    print('=== p1c reach done ===')
if __name__=='__main__': main()
