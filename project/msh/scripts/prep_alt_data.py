"""Merge consecutive same-role messages so strict-alternation templates (Mistral/Llama) accept the data."""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
out=[]
for line in open(src):
    r=json.loads(line); msgs=r['messages']; new=[]; idxmap={}
    for i,m in enumerate(msgs):
        if new and new[-1]['role']==m['role']:
            new[-1]['content']=str(new[-1].get('content') or '')+'\n\n'+str(m.get('content') or '')
            idxmap[i]=len(new)-1
        else:
            new.append({'role':m['role'],'content':m.get('content') or ''}); idxmap[i]=len(new)-1
    al=[]
    for x in r.get('assistant_loss',[]):
        y=dict(x); y['message_index']=idxmap[x['message_index']]; al.append(y)
    r2=dict(r); r2['messages']=new; r2['assistant_loss']=al; out.append(r2)
with open(dst,'w') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('wrote',len(out))
