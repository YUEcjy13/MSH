"""P0-4: where does the code body's NLL sit under theta0's own lead-in?"""
import json
from collections import defaultdict
rows=[r for r in json.load(open('runs/b2/s3/p04_own_leadin_tokens.json')) if r.get('body_tokens')]
agg=defaultdict(float); per={}
for r in rows:
    by=defaultdict(float); top=[]
    for t in r['body_tokens']:
        by[t['cls']]+=t['nll']; top.append((t['nll'],t['tok'],t['cls']))
    tot=sum(by.values())
    per[r['task_id']]={'ell_body':round(tot,2),'tokens':len(r['body_tokens']),
        'share':{k:round(v/max(tot,1e-9),3) for k,v in sorted(by.items(),key=lambda x:-x[1])},
        'top':[{'nll':round(a,2),'tok':b,'cls':c} for a,b,c in sorted(top,reverse=True)[:5]]}
    for k,v in by.items(): agg[k]+=v
    print(json.dumps({r['task_id']:per[r['task_id']]},ensure_ascii=False))
alltot=sum(agg.values())
summary={'n_rows':len(rows),'total_ell_body':round(alltot,2),
         'share':{k:round(v/alltot,3) for k,v in sorted(agg.items(),key=lambda x:-x[1])},
         'per_row':per}
json.dump(summary,open('runs/b2/s3/p04_profile_summary.json','w'),ensure_ascii=False,indent=1)
print('SUMMARY',json.dumps({'n':len(rows),'total':round(alltot,2),'share':summary['share']}))
