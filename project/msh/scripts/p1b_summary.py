"""Summarize P1-b main/control runs with Wilson intervals and per-state table."""
import json, math, sys

def wilson(k,n,z=1.96):
    if n==0: return (0,0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return p,max(0,c-h),min(1,c+h)

def load(f):
    d={}
    for l in open(f):
        if l.startswith('{'):
            x=json.loads(l); k=next(iter(x))
            if 'base' in x[k]: d[k]=x[k]
    return d

arm=sys.argv[1] if len(sys.argv)>1 else 'main'
d=load(f'runs/b2/s3/p1b_{arm}_mth0.json')
old=load(f'runs/b2/s3/p1b_{arm}_partial.json')
n=len(d); b=sum(sum(v['base']) for v in d.values()); a=sum(sum(v['arm']) for v in d.values())
print(f'{arm}: states={n} base={b}/{4*n} arm={a}/{4*n}')
print('base Wilson', tuple(round(x,3) for x in wilson(b,4*n)))
print('arm  Wilson', tuple(round(x,3) for x in wilson(a,4*n)))
for t in sorted(d):
    print(f"{t:12s} base={sum(d[t]['base'])}/4 arm={sum(d[t]['arm'])}/4 | old base={sum(old.get(t,{}).get('base',[]))}/4 old arm={sum(old.get(t,{}).get('arm',[]))}/4")
