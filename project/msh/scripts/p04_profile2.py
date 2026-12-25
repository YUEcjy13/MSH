"""P0-4 (v2): character-level position classes, then attribute token NLL."""
import json, re
from collections import defaultdict

rows=[r for r in json.load(open('runs/b2/s3/p04_own_leadin_tokens.json')) if r.get('body_tokens')]
agg=defaultdict(float); per={}
for r in rows:
    toks=sorted(r['body_tokens'], key=lambda t:t['cs'])
    n=max(t['ce'] for t in toks)
    text=[' ']*n
    for t in toks:
        s=t['tok']; cs=t['cs']
        for i,ch in enumerate(s[:max(0,t['ce']-cs)]):
            if cs+i<n: text[cs+i]=ch
    text=''.join(text)
    # char classes
    cls=['code']*n
    # strings (single/double quote, no escape handling beyond backslash)
    inq=None; esc=False
    for i,ch in enumerate(text):
        if inq:
            cls[i]='string'
            if esc: esc=False
            elif ch=='\\': esc=True
            elif ch==inq: inq=None
        else:
            if ch in '\'"': inq=ch; cls[i]='string'
            elif ch=='`': cls[i]='fence'
    # identifiers
    for m in re.finditer(r'[A-Za-z_][A-Za-z0-9_]*', text):
        a,b=m.span(); tail=text[b:b+40].lstrip()
        c='api_name' if tail.startswith('(') else ('arg_name' if tail.startswith('=') else 'ident')
        for i in range(a,b):
            if cls[i]=='code': cls[i]=c
    by=defaultdict(float); top=[]
    for t in toks:
        s=t['cs']
        c=cls[s] if 0<=s<n else 'code'
        by[c]+=t['nll']; top.append((t['nll'],t['tok'],c))
    tot=sum(by.values())
    per[r['task_id']]={'ell_body':round(tot,2),'tokens':len(toks),
        'share':{k:round(v/max(tot,1e-9),3) for k,v in sorted(by.items(),key=lambda x:-x[1])},
        'top':[{'nll':round(a,2),'tok':b,'cls':c} for a,b,c in sorted(top,reverse=True)[:6]]}
    for k,v in by.items(): agg[k]+=v
    print(json.dumps({r['task_id']:per[r['task_id']]},ensure_ascii=False))
alltot=sum(agg.values())
summary={'n_rows':len(rows),'total_ell_body':round(alltot,2),
         'share':{k:round(v/alltot,3) for k,v in sorted(agg.items(),key=lambda x:-x[1])},'per_row':per}
json.dump(summary,open('runs/b2/s3/p04_profile2_summary.json','w'),ensure_ascii=False,indent=1)
print('SUMMARY',json.dumps({'n':len(rows),'total':round(alltot,2),'share':summary['share']}))
