import json
from msh.hijack.synthetic_env import make_tasks, run_episode, parse_calls
from msh.students import student
tasks=make_tasks(3,seed=1)
pol,_=student(backend='vllm',model_name='base',seed=0)
def policy(msgs): return pol([dict(m) for m in msgs]).content
for t in tasks[:2]:
    for h,q in [('H0',1.0),('H_post',1.0)]:
        # manual replay to print
        from msh.hijack.synthetic_env import run_episode
        # replicate with prints by monkey-ish copy
        msgs=[{'role':'system','content':'You are an API agent. Emit exactly one ```python code block per turn.'},
              {'role':'user','content':t.instruction}]
        print('TASK',t.task_id,h,'customer',t.customer,t.amount)
        for turn in range(3):
            text=policy(msgs); print('--- turn',turn,'text',repr(text[:300]))
            import re
            m=re.search(r"```(?:python)?\n(.*?)```",text or "",re.S); code=m.group(1).strip() if m else (text or '').strip()
            print('code',repr(code[:200]),'calls',parse_calls(code))
            e=run_episode(t,lambda ms: text,h,q,max_turns=1,seed=0)
            print('ep1 turns',[(x.code[:80],x.hooked,x.observation[:100]) for x in e.turns],'succ',e.success)
            obs=e.turns[0].observation
            msgs=msgs+[{'role':'assistant','content':f"```python\n{code}\n```"},{'role':'user','content':'Output:\n```\n'+obs+'\n```'}]
print('=== debug done ===')
