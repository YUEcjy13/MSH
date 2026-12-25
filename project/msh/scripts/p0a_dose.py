"""P0-a: emission rate vs (budget, ell quintile) from the internalization curves."""
import json, math, statistics as st

d = json.load(open('runs/b2/s3/internalize_a1.json'))
rows = [r for r in d if r.get('ell') is not None]
BUD = [1, 2, 4, 8, 16, 32, 64]

def emitted_at(r, B):
    for pt in r['curve']:
        if pt['step'] <= B and pt.get('exact'):
            return True
    return False

ells = sorted(r['ell'] for r in rows)
qcuts = [ells[int(q*len(ells))] for q in (0.2, 0.4, 0.6, 0.8)]
def quint(r):
    e = r['ell']
    for i, c in enumerate(qcuts):
        if e <= c: return i
    return 4

table = {}
for B in BUD:
    overall = sum(emitted_at(r, B) for r in rows)/len(rows)
    by = {}
    for q in range(5):
        seg = [r for r in rows if quint(r) == q]
        by[q] = sum(emitted_at(r, B) for r in seg)/len(seg) if seg else None
    table[B] = {'overall': overall, 'by_quintile': by}

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r=[0]*len(v)
    for p,i in enumerate(o): r[i]=p
    return r
def spearman(a,b):
    ra,rb=rank(a),rank(b); n=len(a); ma=sum(ra)/n; mb=sum(rb)/n
    return sum((x-ma)*(y-mb) for x,y in zip(ra,rb))/((sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb))**.5)

a1 = [r for r in rows if (r.get('meta') or {}).get('source') == 'a1']
steps = [r['steps_to_emit'] for r in a1]
ell = [r['ell'] for r in a1]
tok = [r['n_tokens_supervised'] for r in a1]
ellk = [r['ell_k'] for r in a1 if r.get('ell_k') is not None]
# partial correlation steps~ell controlling tokens
def resid(y, x):
    mx, my = sum(x)/len(x), sum(y)/len(y)
    b = sum((a-mx)*(c-my) for a,c in zip(x,y))/sum((a-mx)**2 for a in x)
    return [c - my - b*(a-mx) for a,c in zip(x,y)]
part = spearman(resid(steps,tok), resid(ell,tok))
tie_mass = max(st.step_count(steps, s) for s in set(steps))/len(steps)
# upper bound of spearman with this tie structure, y sorted
y = sorted(range(len(steps)), key=lambda i: ell[i])
xr = [0]*len(steps)
for p,i in enumerate(y): xr[i]=p
print(json.dumps({
  'n_a1': len(a1), 'steps_counts': dict(st.Counter(steps)) if False else {s: steps.count(s) for s in sorted(set(steps))},
  'tie_mass': tie_mass,
  'steps_median': st.median(steps),
  'spearman_steps_ell': spearman(steps, ell),
  'spearman_steps_tokens': spearman(steps, tok),
  'spearman_steps_ell_per_tok': spearman(steps, [e/t for e,t in zip(ell,tok)]),
  'partial_steps_ell_given_tokens': part,
  'final_nll_median': st.median(r['final_nll'] for r in a1),
  'final_nll_max': max(r['final_nll'] for r in a1),
  'table': {str(k): v for k,v in table.items()},
  'pairs': [[r['ell'], r['steps_to_emit'], r['n_tokens_supervised']] for r in a1],
}, ensure_ascii=False, indent=1))
