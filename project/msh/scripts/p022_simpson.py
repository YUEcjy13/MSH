"""P0-22: Simpson check for rho(ell, Qhat) — stratified and within-level centered."""
import json, statistics
from scipy.stats import spearmanr
rows=[]
for x in json.load(open('runs/b2/s3/per_level_ell_table.json')):
    if x.get('q_mean') is None: continue
    lv=int(x['probe_id'].split('@L')[-1])
    rows.append({'state':x['task_id'],'level':lv,'ell':x['ell'],'q':x.get('q_mean'),'tokens':x.get('tokens')})
rows=[r for r in rows if r['q'] is not None and r['ell'] is not None]
def rho(a,b): return spearmanr(a,b).statistic
out={'n':len(rows),'all':{'rho_ell_q':rho([r['ell'] for r in rows],[r['q'] for r in rows]),
                          'rho_tok_q':rho([r['tokens'] for r in rows],[r['q'] for r in rows])}}
for name,cond in [('L4',lambda r:r['level']==4),('L0-L3',lambda r:r['level']<4),('L0-L2',lambda r:r['level']<=2),('L2-L3',lambda r:r['level'] in (2,3))]:
    sub=[r for r in rows if cond(r)]
    if len(sub)>2: out[name]={'n':len(sub),'rho_ell_q':rho([r['ell'] for r in sub],[r['q'] for r in sub]),
                              'rho_tok_q':rho([r['tokens'] for r in sub],[r['q'] for r in sub])}
# within-level centering
by={}
for r in rows: by.setdefault(r['level'],[]).append(r)
e=[];q=[]
for lv,rs in by.items():
    me=statistics.mean(r['ell'] for r in rs); mq=statistics.mean(r['q'] for r in rs)
    for r in rs: e.append(r['ell']-me); q.append(r['q']-mq)
out['within_centered']={'rho_ell_q':rho(e,q),'n':len(e)}
out['level_means']={str(lv):{'n':len(rs),'mean_ell':round(statistics.mean(r['ell'] for r in rs),2),
                              'mean_q':round(statistics.mean(r['q'] for r in rs),3),
                              'mean_tokens':round(statistics.mean(r['tokens'] for r in rs),1)} for lv,rs in sorted(by.items())}
json.dump(out,open('runs/b2/s3/p022_simpson.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(out,indent=1))
