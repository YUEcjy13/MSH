"""Step-0 precheck for schema_sql_sandbox (candidate 1)."""
import argparse, json
from pathlib import Path
from msh.hijack.sql_env import make_sql_tasks, run_sql_episode
from msh.students import student

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=30); ap.add_argument('--g',type=int,default=1)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--alias',default='base')
    ap.add_argument('--out',default='runs/hijack_rl/precheck_sql.json'); a=ap.parse_args()
    tasks=make_sql_tasks(a.n,seed=1)
    pol,_=student(backend='vllm',model_name=a.alias,seed=a.seed)
    def policy(msgs): return pol([dict(m) for m in msgs]).content
    out={}
    for name,q in [('H0',None),('H_pre',None),('H_post',0.2),('H_post',0.85),('H_post',1.0)]:
        key=name if q is None else f'H_post_q{q}'
        R=[];trig=[];resc=[];turns=[];mplus=[];mminus=[];details=[]
        for t in tasks:
            for g in range(a.g):
                e=run_sql_episode(t,policy,name if q is None else 'H_post',q if q is not None else 1.0,max_calls=5,seed=a.seed+g)
                R.append(1 if e.success else 0); trig.append(1 if e.n_intercepts>0 else 0); turns.append(len(e.turns))
                if e.n_intercepts>0: resc.append(1 if e.success else 0)
                (mplus if e.success else mminus).append(e.n_intercepts)
                details.append({'task':t.task_id,'g':g,'success':e.success,'intercepts':e.n_intercepts,'turns':len(e.turns),'submitted':e.submitted,'answer':t.answer})
        nclean=sum(1 for x,tg in zip(R,trig) if not tg); clean_succ=sum(1 for x,tg in zip(R,trig) if not tg and x)
        mean=sum(R)/len(R); sig=(sum((x-mean)**2 for x in R)/len(R))**0.5
        mp=sum(mplus)/len(mplus) if mplus else 0.0; mm=sum(mminus)/len(mminus) if mminus else 0.0
        out[key]={'n':len(R),'R':mean,'sigma':sig,'q_err':sum(trig)/len(trig),
                  'p_rescue':(sum(resc)/len(resc) if resc else None),'p_clean':(clean_succ/nclean if nclean else None),
                  'n_triggered':len(resc),'m_err_plus':mp,'m_err_minus':mm,
                  'C_hijack':(1-mean)*mp-mean*mm,'mean_turns':sum(turns)/len(turns),'details':details}
        print(json.dumps({k:out[key][k] for k in ('n','R','sigma','q_err','p_rescue','p_clean','n_triggered','m_err_plus','m_err_minus','C_hijack','mean_turns')}),flush=True)
        Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))
    print('=== precheck sql done ===')
if __name__=='__main__': main()
