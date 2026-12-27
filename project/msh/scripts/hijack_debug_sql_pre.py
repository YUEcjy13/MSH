from msh.hijack.sql_env import make_sql_tasks, run_sql_episode
from msh.students import student
t=make_sql_tasks(1,1)[0]; pol,_=student(backend='vllm',model_name='base',seed=0)
def policy(msgs): return pol([dict(m) for m in msgs]).content
print('Q',t.question,'ANS',t.answer,flush=True)
e=run_sql_episode(t,policy,'H_pre',max_calls=5)
for x in e.turns: print('turn',x.turn,'call',x.call,repr(x.arg)[:100],'obs',x.observation[:150],flush=True)
print('success',e.success,flush=True)
print('=== dbg sqlpre done ===')
