"""P1-b step 2: rollout each state's task with its overfed adapter, the control, and theta0."""
import argparse, json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mapping',required=True)
    ap.add_argument('--arm',choices=['main','control'],required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--repeats',type=int,default=4)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--seed',type=int,default=100); ap.add_argument('--max-steps',type=int,default=40)
    a=ap.parse_args()
    from msh.backends import RolloutBackend
    from msh.harness import DeploymentHarness
    m=json.load(open(a.mapping)); h=DeploymentHarness(harness_id='H0')
    out={}
    if Path(a.out).exists():
        try: out=json.loads(Path(a.out).read_text())
        except Exception: out={}
    if out: print(json.dumps({'resume_from':len(out)}),flush=True)
    for t,info in sorted(m.items()):
        if t in out:
            continue
        rb=RolloutBackend(max_steps=a.max_steps,workers=a.workers,seed=a.seed,model_name='theta0')
        base=rb.rollout_repeats([t],h,repeats=a.repeats,model_name='theta0')
        arm=rb.rollout_repeats([t],h,repeats=a.repeats,model_name=f"{a.arm}_{t}")
        out[t]={'base':[bool(x.success) for x in base[t]],'arm':[bool(x.success) for x in arm[t]]}
        print(json.dumps({t:out[t]}),flush=True)
    Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1))

if __name__=='__main__': main()
