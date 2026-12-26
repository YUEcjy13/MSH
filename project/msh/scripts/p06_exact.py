"""P0-10: exact tests for Spearman(perturbed NLL, survival) vs Spearman(ell, survival)."""
import json, itertools
from scipy.stats import spearmanr

d=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows=[]
for t,v in d.items():
    if v['orig']['exact']:
        rows.append({'t':t,'ell':tab[t]['ell'],'pnll':v['perturbed']['nll'],'s':1 if v['perturbed']['exact'] else 0})
n=len(rows); ell=[r['ell'] for r in rows]; pn=[r['pnll'] for r in rows]; sv=[r['s'] for r in rows]
obs1=spearmanr(pn,sv).statistic; obs2=spearmanr(ell,sv).statistic; obs=obs1-obs2
print(json.dumps({'n':n,'rho_pnll':round(obs1,4),'rho_ell':round(obs2,4),'diff':round(obs,4)}))

# Test 1: paired permutation over 2^n configs
diffs=[]
for mask in range(1<<n):
    a=[(ell[i],pn[i])[ (mask>>i)&1 ] for i in range(n)]  # swapped variable under permutation
    b=[(pn[i],ell[i])[ (mask>>i)&1 ] for i in range(n)]
    diffs.append(spearmanr(a,sv).statistic - spearmanr(b,sv).statistic)
diffs.sort()
p1=sum(1 for x in diffs if x<=obs+1e-12)/len(diffs)
q=lambda p: diffs[int(p*(len(diffs)-1))]
print(json.dumps({'perm_configs':len(diffs),'p_le_obs':round(p1,6),'q025':round(q(.025),4),'q50':round(q(.5),4),'q975':round(q(.975),4)}))

# Test 2: enumerate all C(n,k) failure sets, k = number of failures
k=sv.count(0); combos=list(itertools.combinations(range(n),k)); r1=[]; r2=[]
for fails in combos:
    s=[0 if i in fails else 1 for i in range(n)]
    r1.append(spearmanr(pn,s).statistic); r2.append(spearmanr(ell,s).statistic)
p_pn=sum(1 for x in r1 if x<=obs1+1e-12)/len(r1)
p_el=sum(1 for x in r2 if x<=obs2+1e-12)/len(r2)
print(json.dumps({'failures':k,'combos':len(combos),'p_pnll':round(p_pn,6),'p_ell':round(p_el,6)}))
out={'n':n,'rows':rows,'rho_pnll':obs1,'rho_ell':obs2,'diff':obs,
     'perm':{'configs':len(diffs),'p_le_obs':p1,'q025':q(.025),'q50':q(.5),'q975':q(.975)},
     'enum':{'failures':k,'combos':len(combos),'p_pnll':p_pn,'p_ell':p_el}}
json.dump(out,open('runs/b2/s3/p06_exact.json','w'),ensure_ascii=False,indent=1)
