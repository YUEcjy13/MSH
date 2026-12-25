"""P1-c pilot: harvest corrective actions from theta0's own distribution (30 states)."""
import argparse, glob, json
from pathlib import Path
from msh.agent import extract_code
from msh.trace import Step, Trajectory

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--records',required=True); ap.add_argument('--rollouts',required=True)
    ap.add_argument('--alias',default='theta0'); ap.add_argument('--n-samples',type=int,default=6)
    ap.add_argument('--n-verify',type=int,default=2); ap.add_argument('--q-min',type=float,default=0.5)
    ap.add_argument('--per-stratum',type=int,default=6); ap.add_argument('--max-steps',type=int,default=40)
    ap.add_argument('--out',required=True); ap.add_argument('--summary',required=True)
    a=ap.parse_args()
    from msh.counterfactual import estimate_q
    from msh.students import student
    rows=[json.loads(l) for l in open(a.records) if l.strip()]
    # stratify tasks by their minimum A1 candidate ell (from a1_decomposition if present)
    dec={}
    try:
        dec=json.load(open('runs/b2/s3/a1_decomposition.json'))['per_level']
    except Exception: pass
    bytask={}
    for k,v in dec.items():
        bytask.setdefault(k.split('@')[0],[]).append(v['decision'])
    tasks=[r for r in rows if r['task_id'] in bytask]
    tasks.sort(key=lambda r:min(bytask[r['task_id']]))
    # pick per-stratum evenly across the sorted list
    if len(tasks)>a.per_stratum*5:
        step=len(tasks)//5; picked=[]
        for q in range(5):
            seg=tasks[q*step:(q+1)*step]
            picked+=seg[:a.per_stratum]
        tasks=picked
    print(json.dumps({'n_tasks':len(tasks)}),flush=True)
    pol,_=student(model_name=a.alias,seed=20261225)
    def traj_for(t):
        fs=glob.glob(f'{a.rollouts}/**/{t}.json',recursive=True)
        return Trajectory.load(fs[0]) if fs else None
    out=[]; summary={}
    for i,r in enumerate(tasks,1):
        t=r['task_id']; k=int((r.get('meta') or {}).get('k_star',-1)); traj=traj_for(t)
        if traj is None or k<0: summary[t]={'error':'missing'}; continue
        seen=set(); verified=[]
        for s in range(a.n_samples):
            po=pol([dict(m) for m in r['prefix']])
            code,assistant=extract_code(po.content or '')
            if not code or code in seen: continue
            seen.add(code)
            act=Step(index=k,assistant=assistant,code=code,output='',source='student')
            try:
                est=estimate_q(traj,k,act,n=a.n_verify,max_steps=a.max_steps,workers=a.n_verify,
                               model_name=a.alias,harness_suffix='',hook_spec=[])
            except Exception as e:
                continue
            if est.q>=a.q_min:
                verified.append({'code':code,'assistant':assistant,'q':est.q})
        summary[t]={'n_unique':len(seen),'n_verified':len(verified)}
        for j,v in enumerate(verified):
            out.append({'task_id':f'{t}@p1c{j}','messages':r['prefix']+[{'role':'assistant','content':v['assistant']}],
                        'assistant_loss':[{'message_index':len(r['prefix']),'mode':'full'}],
                        'meta':{'repair_only':True,'task':t,'k_star':k,'q':v['q'],'source':'p1c'}})
        print(json.dumps({t:summary[t]}),flush=True)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out,'w') as f:
        for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    Path(a.summary).write_text(json.dumps(summary,ensure_ascii=False,indent=1))
    print(json.dumps({'n_tasks':len(tasks),'n_verified':len(out)}),flush=True)

if __name__=='__main__': main()
