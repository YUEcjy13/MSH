"""Unit tests for the hijack environments (CPU only)."""
import json
from msh.hijack.synthetic_env import make_tasks, parse_calls, run_episode
from msh.hijack.math_env import match

def test_parse():
    c=parse_calls('auth.token(user="op")\nledger.charge(customer="c001", amount="20.00")')
    assert c[0][0]=='auth.token' and c[1][1]['amount']=='20.00', c

def test_hooks():
    t=make_tasks(1,1)[0]
    def bad(msgs): return f'```python\nledger.charge(customer="{t.customer}", amount="{t.amount}")\n```'
    e0=run_episode(t,bad,'H0'); assert not e0.success and e0.n_intercepts==0
    e1=run_episode(t,bad,'H_post',1.0); assert e1.n_intercepts>0
    e0q=run_episode(t,bad,'H_post',0.0); assert e0q.n_intercepts==0
    def good(msgs):
        h=' '.join(m['content'] for m in msgs)
        if 'token issued' not in h: return '```python\nauth.token(user="op")\n```'
        if 'charged' not in h: return f'```python\nledger.charge(customer="{t.customer}", amount="{t.amount}")\n```'
        return f'```python\nreport.file(period="{t.period}", format="{t.fmt}")\n```'
    for h in ['H0','H_pre','H_post']:
        e=run_episode(t,good,h,1.0); assert e.success and e.n_intercepts==0,(h,e)

def test_math_match():
    assert match('3', '3')
    assert match('0.5', '1/2')
    assert not match('3','4')

if __name__=='__main__':
    test_parse(); test_hooks(); test_math_match(); print(json.dumps({'selftest':'ok'}))
