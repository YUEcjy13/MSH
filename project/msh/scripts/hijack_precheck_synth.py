"""Step-0 precheck for the synthetic credit-hijacking environment."""
import argparse, json, os
from pathlib import Path
from msh.hijack.synthetic_env import make_tasks, run_episode
from msh.students import student

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=40); ap.add_argument('--variant',default='auth'); ap.add_argument('--g',type=int,default=4)
    ap.add_argument('--max-turns',type=int,default=6); ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--alias',default='base')
    ap.add_argument('--out',default='runs/hijack_rl/precheck_synth.json')
    a=ap.parse_args()
    tasks=make_tasks(a.n,seed=1,variant=a.variant)
    pol,_=student(backend='vllm',model_name=a.alias,seed=a.seed)
    def policy(msgs): return pol([dict(m) for m in msgs]).content
    configs=[('H0',None,None),('H_pre',None,None),
             ('H_post',0.2,1.0),('H_post',0.85,1.0),('H_post',1.0,1.0)]
    out={}
    for name,q,hs in configs:
        key=name if q is None else f'H_post_q{q}'
        R=[]; trig=[]; resc=[]; turns=[]; details=[]
        for t in tasks:
            for g in range(a.g):
                e=run_episode(t,policy,name if q is None else 'H_post',q or 1.0,
                              max_turns=a.max_turns,seed=a.seed+g)
                R.append(1 if e.success else 0); trig.append(1 if e.n_intercepts>0 else 0)
                turns.append(len(e.turns))
                if e.n_intercepts>0: resc.append(1 if e.success else 0)
                details.append({'task':t.task_id,'g':g,'success':e.success,'intercepts':e.n_intercepts,
                                'turns':len(e.turns)})
        nclean=sum(1 for x,tg in zip(R,trig) if not tg)
        clean_succ=sum(1 for x,tg in zip(R,trig) if not tg and x)
        mean=sum(R)/len(R); var=sum((x-mean)**2 for x in R)/len(R)
        out[key]={'n':len(R),'R':mean,'sigma':var**0.5,'q_err':sum(trig)/len(trig),
                  'p_rescue':(sum(resc)/len(resc) if resc else None),'p_clean':(clean_succ/nclean if nclean else None),
                  'n_triggered':len(resc),'n_clean':nclean,'mean_turns':sum(turns)/len(turns),'details':details}
        print(json.dumps({k:out[key][k] for k in ('n','R','sigma','q_err','p_rescue','p_clean','n_triggered','n_clean','mean_turns')}),flush=True)
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))
    # alignment H_pre vs H_post q=0.85
    if 'H_pre' in out and 'H_post_q0.85' in out:
        gap=abs(out['H_pre']['R']-out['H_post_q0.85']['R'])
        print(json.dumps({'alignment_gap_pp':round(gap*100,2)}))
    print('=== precheck synth done ===')
if __name__=='__main__': main()
