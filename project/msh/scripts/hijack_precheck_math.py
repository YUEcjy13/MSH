"""Step-0 precheck for MATH-Python reactive harness."""
import argparse, json
from pathlib import Path
from msh.hijack.math_env import load_math, run_math_episode
from msh.students import student

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data/hijack/MATH-500/test.jsonl')
    ap.add_argument('--n',type=int,default=60); ap.add_argument('--g',type=int,default=2)
    ap.add_argument('--max-turns',type=int,default=4); ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--alias',default='base'); ap.add_argument('--out',default='runs/hijack_rl/precheck_math.json')
    a=ap.parse_args()
    rows=load_math(a.data,levels=(3,4,5),n=a.n)
    pol,_=student(backend='vllm',model_name=a.alias,seed=a.seed)
    def policy(msgs): return pol([dict(m) for m in msgs]).content
    configs=[('H0',None),('H_pre',None),('H_post',0.2),('H_post',0.85),('H_post',1.0)]
    out={}
    for name,q in configs:
        key=name if q is None else f'H_post_q{q}'
        R=[]; trig=[]; resc=[]; turns=[]; details=[]
        for r in rows:
            for g in range(a.g):
                e=run_math_episode(r,policy,name if q is None else 'H_post',q if q is not None else 1.0,
                                   max_turns=a.max_turns,seed=a.seed+g)
                R.append(1 if e.success else 0); trig.append(1 if e.n_intercepts>0 else 0)
                turns.append(len(e.turns))
                if e.n_intercepts>0: resc.append(1 if e.success else 0)
                details.append({'task':r['unique_id'],'g':g,'success':e.success,'intercepts':e.n_intercepts,'turns':len(e.turns)})
        out[key]={'n':len(R),'R':sum(R)/len(R),'trigger_rate':sum(trig)/len(trig),
                  'p_rescue':(sum(resc)/len(resc) if resc else None),'n_triggered':len(resc),
                  'mean_turns':sum(turns)/len(turns),'details':details}
        print(json.dumps({k:out[key][k] for k in ('n','R','trigger_rate','p_rescue','n_triggered','mean_turns')}),flush=True)
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))
    print('=== precheck math done ===')
if __name__=='__main__': main()
