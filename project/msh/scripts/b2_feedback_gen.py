"""Generate short corrective feedback for every repaired state (P0, zero training)."""
from __future__ import annotations
import json
from pathlib import Path
from msh.llm import ChatModel

PROMPT = """You are a debugging coach. A student agent failed an AppWorld task.
Failure category: {category}
Failure reason: {error}
Failure observation: {signature}
The teacher's validated repair action was:
{action}
Write at most 3 short sentences of feedback that tells the student what to check or change.
Do not quote code, task ids, emails, phone numbers, ids, amounts, or reference-solution values.
Return only the feedback text."""
def main():
    repairs = json.load(open('runs/full/b2_ladder32_merged/round_000/repairs.json'))
    teacher = ChatModel()
    out = {}
    for x in repairs:
        if x.get('status') != 'repaired': continue
        lv = x.get('chosen_level')
        lr = next((l for l in x.get('levels', []) if l.get('level') == lv), {})
        action = lr.get('best_action') or x.get('spliced') or ''
        prompt = PROMPT.format(category=x.get('category'), error=x.get('error') or '',
                               signature=(x.get('failure_signature') or '')[:1200],
                               action=str(action)[:3000])
        r = teacher.chat([{'role': 'user', 'content': prompt}], tag='feedback_gen', max_tokens=1200)
        out[x['task_id']] = (r.content or '').strip()
        print(x['task_id'], out[x['task_id']][:120], flush=True)
    Path('runs/b2/s3/feedback_texts.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
if __name__ == '__main__': main()
