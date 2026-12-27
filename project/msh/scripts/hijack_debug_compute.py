import json
from msh.hijack.synthetic_env import make_tasks, run_episode
from msh.students import student
t=make_tasks(1,1,variant='compute')[0]; print('correct',t.correct_amount, t.instruction[:200])
pol,_=student(backend='vllm',model_name='base',seed=0)
def policy(msgs): return pol([dict(m) for m in msgs]).content
msgs=[{'role':'system','content':'You are an API agent. Emit exactly one ```python code block per turn.'},{'role':'user','content':t.instruction}]
for i in range(3):
    text=policy(msgs); print('---',i,repr(text[:500]))
    e=run_episode(t,lambda m:text,'H_post',1.0,max_turns=1,seed=0)
    print('obs',e.turns[0].observation[:300],'succ',e.success)
    msgs=msgs+[{'role':'assistant','content':text},{'role':'user','content':'Output:\n```\n'+e.turns[0].observation+'\n```'}]
print('=== dbg compute done ===')
