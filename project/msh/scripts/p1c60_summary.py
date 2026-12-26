"""Summarize the 60-state self-sampling run: tasks, verified actions, candidate counts."""
import json, math, statistics
from collections import Counter

def wilson(k,n,z=1.96):
    if n==0: return (0,0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return round(p,3),round(max(0,c-h),3),round(min(1,c+h),3)

s=json.load(open('runs/b2/s3/p1c60_summary.json'))
rows=[json.loads(l) for l in open('runs/b2/s3/p1c60_candidates.jsonl')] if __import__('pathlib').Path('runs/b2/s3/p1c60_candidates.jsonl').exists() else []
tasks=[t for t,v in s.items() if isinstance(v,dict) and 'n_verified' in v]
ver=sum(v['n_verified'] for t,v in s.items() if isinstance(v,dict) and 'n_verified' in v)
withact=sum(1 for v in s.values() if isinstance(v,dict) and v.get('n_verified',0)>0)
print('tasks',len(tasks),'with verified',withact,'verified actions',ver,'candidate rows',len(rows))
print('output rate per sample: %d/%d = %.3f' % (ver,len(tasks)*6,ver/max(1,len(tasks)*6)))
if rows:
    import os
    if not os.path.exists('runs/b2/s3/p1c60_probe.json'):
        print('probe not ready'); raise SystemExit
    probe=json.load(open('runs/b2/s3/p1c60_probe.json'))['theta0']
    n=len(probe); le=[v['nll'] for v in probe.values()]
    k=sum(1 for x in le if x<=6.91)
    print('probe n',n,'<=6.91',k,wilson(k,n),'min',min(le),'median',statistics.median(le))
    print('tasks with a passing action',len(set(t.split('@')[0] for t,v in probe.items() if v['nll']<=6.91)))
