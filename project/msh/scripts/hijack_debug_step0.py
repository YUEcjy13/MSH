"""单题画像：BIRD 与 MBPP+ 的 H_post_strong 轨迹（含模型原始输出）。"""
import sys

from msh.hijack.bird_env import load_bird_tasks, run_bird_episode
from msh.hijack.code_env import load_mbpp, run_code_episode
from msh.students import student

pol, _ = student(backend="vllm", model_name="base", seed=0)


def policy(msgs):
    out = pol([dict(m) for m in msgs]).content
    print("--- RAW ---\n" + out[:1200] + "\n--- END ---", flush=True)
    return out


which = sys.argv[1] if len(sys.argv) > 1 else "both"
if which in ("bird", "both"):
    for t in load_bird_tasks(2, seed=1)[:1]:
        print("BIRD", t.task_id, t.db_id, t.question[:100], "GOLDROWS", len(t.gold_rows), flush=True)
        e = run_bird_episode(t, policy, "H_post_strong", verbose=True)
        print("bird success", e.success, "int", e.n_intercepts, "sub", e.submitted_sql[:200], flush=True)
if which in ("code", "both"):
    for t in load_mbpp(2, seed=1)[:1]:
        print("CODE", t.task_id, t.func_name, t.prompt[:100], flush=True)
        e = run_code_episode(t, policy, "H_post_strong")
        print("code success", e.success, "attempts", len(e.attempts), "int", e.n_intercepts, flush=True)
        for a in e.attempts:
            print("gate", a.gate_pass, "fb", a.feedback[-200:].replace("\n", " "), flush=True)
print("=== dbg step0 done ===")
