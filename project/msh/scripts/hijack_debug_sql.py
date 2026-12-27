import json
from msh.hijack.sql_env import make_sql_tasks, run_sql_episode, parse_call
from msh.students import student
ts=make_sql_tasks(2,1); pol,_=student(backend='vllm',model_name='base',seed=0)
def policy(msgs): return pol([dict(m) for m in msgs]).content
for t in ts[:1]:
    print('Q',t.question,'ANS',t.answer,flush=True)
    e=run_sql_episode(t,policy,'H0',max_calls=5)
    for x in e.turns: print('turn',x.turn,'call',x.call,repr(x.arg)[:120],'obs',x.observation[:200],flush=True)
    print('success',e.success,'submitted',e.submitted,flush=True)
print('=== dbg sql done ===')
