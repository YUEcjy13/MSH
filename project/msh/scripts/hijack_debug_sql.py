"""Dump raw SQL-sandbox trajectories for H0 / H_pre / H_post."""
import sys
from msh.hijack.sql_env import make_sql_tasks, run_sql_episode
from msh.students import student

ts = make_sql_tasks(2, 1)
pol, _ = student(backend='vllm', model_name='base', seed=0)

def policy(msgs):
    out = pol([dict(m) for m in msgs]).content
    print('--- MODEL RAW ---\n' + out + '\n--- END RAW ---', flush=True)
    return out

for t in ts[:1]:
    print('Q', t.question, 'ANS', t.answer, flush=True)
    for harness, q in [('H0', 1.0), ('H_pre', 1.0), ('H_post', 0.85)]:
        print(f'===== {harness} q={q} =====', flush=True)
        e = run_sql_episode(t, policy, harness, q=q, max_calls=5, seed=0)
        for x in e.turns:
            print('turn', x.turn, 'call', x.call, repr(x.arg)[:160],
                  'hooked', x.hooked, 'obs', x.observation[:200], flush=True)
        print('success', e.success, 'submitted', e.submitted, 'n_int', e.n_intercepts, flush=True)
print('=== dbg sql done ===')
