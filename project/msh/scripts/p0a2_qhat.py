"""P0-A2: Qhat for 25 pure-teacher A1 candidates, stratified by ell; within-teacher rho(ell,Qhat)."""
import argparse, glob, json
from pathlib import Path
from msh.counterfactual import estimate_q
from msh.trace import Step, Trajectory
from msh.agent import extract_code
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='runs/b2/s3/a1_candidates.jsonl')
    ap.add_argument('--probs',default='runs/b2/s3/a1_logprobs.json')
    ap.add_argument('--rollouts',default='runs/b2/warmstart_rollout_s100')
    ap.add_argument('--alias',default='theta0'); ap.add_argument('--per-stratum',type=int,default=5)
    ap.add_argument('--n',type=int,default=8); ap.add_argument('--repeats',type=int,default=2)
    ap.add_argument('--max-steps',type=int,default=40); ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--out',default='runs/b2/s3/p0a2_qhat.json')
    a=ap.parse_args()
    rows=[json.loads(l) for l in open(a.data) if l.strip()]
    probs=json.load(open(a.probs))['theta0']
    rows=[r for r in rows if r['task_id'] in probs]
    rows.sort(key=lambda r:probs[r['task_id']]['nll'])
    n=len(rows); picked=[]
    for q in range(5): picked+=rows[q*n//5:(q+1)*n//5][:a.per_stratum]
    print(json.dumps({'n_picked':len(picked)}),flush=True)
    out=[]
    for i,r in enumerate(picked,1):
        t=r['meta']['task']; k=int(r['meta']['k_star'])
        fs=glob.glob(f'{a.rollouts}/**/{t}.json',recursive=True)
        if not fs: out.append({'id':r['task_id'],'error':'no traj'}); continue
        traj=Trajectory.load(fs[0]); content=str(r['messages'][-1].get('content') or '')
        code,assistant=extract_code(content)
        succ=0; tot=0
        for _ in range(a.repeats):
            act=Step(index=k,assistant=assistant,code=code,output='',source='teacher')
            try:
                est=estimate_q(traj,k,act,n=a.n,max_steps=a.max_steps,workers=a.workers,model_name=a.alias)
                succ+=est.successes; tot+=est.n
            except Exception as e:
                pass
        out.append({'id':r['task_id'],'task':t,'k':k,'ell':probs[r['task_id']]['nll'],
                    'q':(succ/tot if tot else None),'n':tot})
        print(json.dumps(out[-1]),flush=True)
        Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))
    print('=== p0a2 done ===')
if __name__=='__main__': main()
