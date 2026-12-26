"""P0-4 v3: AST-based position classes for the code body (calibrates E56)."""
import json, ast
from collections import defaultdict

rows=[r for r in json.load(open('runs/b2/s3/p04_own_leadin_tokens.json')) if r.get('body_tokens')]

def spans_for(code, base):
    """Return list of (start,end,class) in body-text coordinates."""
    try: tree=ast.parse(code)
    except SyntaxError: return None
    out=[]
    parents={}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node): parents[ch]=node
    for node in ast.walk(tree):
        r=getattr(node,'lineno',None)
        if not r: continue
        if isinstance(node,ast.Call):
            f=node.func
            if isinstance(f,ast.Name): out.append((f.lineno,f.col_offset,f.end_lineno,f.end_col_offset,'api_name'))
            elif isinstance(f,ast.Attribute): out.append((f.lineno,f.col_offset,f.end_lineno,f.end_col_offset,'api_name'))
        elif isinstance(node,ast.keyword) and node.arg:
            # keyword node lacks position of the name; use value's line/col minus len(arg)
            v=node.value
            if getattr(v,'lineno',None):
                out.append((v.lineno,v.col_offset-len(node.arg),v.lineno,v.col_offset,'arg_name'))
        elif isinstance(node,ast.Constant):
            out.append((node.lineno,node.col_offset,node.end_lineno,node.end_col_offset,'string'))
        elif isinstance(node,ast.Attribute):
            out.append((node.lineno,node.col_offset,node.end_lineno,node.end_col_offset,'ident'))
        elif isinstance(node,ast.Name):
            out.append((node.lineno,node.col_offset,node.end_lineno,node.end_col_offset,'ident'))
    # convert (line,col) to absolute char offsets in code
    line_starts=[0]
    for i,ch in enumerate(code):
        if ch=='\n': line_starts.append(i+1)
    abs_spans=[]
    for l1,c1,l2,c2,cls in out:
        if l1-1>=len(line_starts) or l2-1>=len(line_starts): continue
        s=line_starts[l1-1]+c1; e=line_starts[l2-1]+c2
        abs_spans.append((s+base,e+base,cls))
    return abs_spans

agg=defaultdict(float); per={}; n_ast=0
for r in rows:
    toks=sorted(r['body_tokens'], key=lambda t:t['cs']); n=max(t['ce'] for t in toks)
    text=[' ']*n
    for t in toks:
        s=t['tok']; cs=t['cs']
        for i,ch in enumerate(s[:max(0,t['ce']-cs)]):
            if cs+i<n: text[cs+i]=ch
    text=''.join(text)
    cls=['code']*n
    # fences and strings from char scan
    inq=None
    for i,ch in enumerate(text):
        if ch=='`': cls[i]='fence'
        elif inq:
            cls[i]='string'
            if ch==inq: inq=None
        elif ch in '\'"': inq=ch; cls[i]='string'
    # locate code block in body text
    a=text.find('```python'); a=text.find('\n',a)+1 if a>=0 else 0
    b=text.rfind('```'); b=b if b>=a else n
    code=text[a:b]
    sp=spans_for(code,a)
    if sp is not None:
        n_ast+=1
        for s,e,c in sp:
            for i in range(max(0,s),min(n,e)):
                if cls[i] in ('code','ident'): cls[i]=c
    by=defaultdict(float)
    for t in toks:
        s=t['cs']; c=cls[s] if 0<=s<n else 'code'; by[c]+=t['nll']
    tot=sum(by.values())
    per[r['task_id']]={'ell_body':round(tot,2),'share':{k:round(v/max(tot,1e-9),3) for k,v in sorted(by.items(),key=lambda x:-x[1])}}
    for k,v in by.items(): agg[k]+=v
alltot=sum(agg.values())
summary={'n_rows':len(rows),'n_ast_parsed':n_ast,'total_ell_body':round(alltot,2),
  'share':{k:round(v/alltot,3) for k,v in sorted(agg.items(),key=lambda x:-x[1])},'per_row':per}
json.dump(summary,open('runs/b2/s3/p04_profile3_summary.json','w'),ensure_ascii=False,indent=1)
print(json.dumps({'n':len(rows),'ast_parsed':n_ast,'total':round(alltot,2),'share':summary['share']},ensure_ascii=False))
