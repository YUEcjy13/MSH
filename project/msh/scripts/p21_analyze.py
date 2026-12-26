"""P2-1 analysis: 8B threshold, A1 emission, teacher premium."""
import json, statistics
from scipy.stats import fisher_exact
lad=json.load(open('runs/b2/s3/p21_ladder_steps8b.json'))
rows=[r for r in lad if 'skipped' not in r]
mem=[r for r in rows if r.get('steps_to_emit') is not None]
print('ladder n',len(rows),'memorized<=16',len(mem))
for r in sorted(rows,key=lambda x:(x.get('ell') or 1e9)):
    print(f"{r['task_id']:22s} ell8b={r.get('ell')} steps={r.get('steps_to_emit')} zs={r.get('zero_shot_exact')}")
ells=[r['ell'] for r in rows if r.get('ell') is not None]
print('ell min/median/max',min(ells),statistics.median(ells),max(ells))
a1=json.load(open('runs/b2/s3/p21_a1_steps8b.json'))
a1=[r for r in a1 if 'skipped' not in r]
for K in [0,1,2,4,8]:
    e=sum(1 for r in a1 if r.get('steps_to_emit') is not None and r['steps_to_emit']<=K)
    print(f'A1 <= {K} steps: {e}/{len(a1)}')
ol=json.load(open('runs/b2/s3/p21_own_leadin_8b.json'))
tab={r['task_id']:r for r in ol}
pairs=[]
for t,r in tab.items():
    base=t.split('@')[0]
    if t.endswith('@L4'):
        lows=[x for x in ol if x['task_id'].split('@')[0]==base and x['task_id'].split('@')[-1] in ('L0','L1','L2','L3')]
        if lows:
            low=min(lows,key=lambda x:x.get('ell_code_own_lead') or 1e9)
            if low.get('ell_code_own_lead') and r.get('ell_code_own_lead'):
                pairs.append((base,low['ell_code_own_lead'],r['ell_code_own_lead'],r['ell_code_own_lead']/low['ell_code_own_lead']))
print('pairs',len(pairs))
for p in pairs: print(p[0],round(p[1],1),round(p[2],1),round(p[3],2))
if pairs: print('median ratio',statistics.median(p[3] for p in pairs),'higher',sum(1 for p in pairs if p[3]>1),'/',len(pairs))
