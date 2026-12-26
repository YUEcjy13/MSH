"""P0-1: per-state table for E57 (training row, scored row, base, exactness, first-mismatch token)."""
import json, re
from transformers import AutoTokenizer
from scripts.train_sft import SFTDataset
from scripts.internalize_probe import _suffix_start

MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',local_files_only=True)
tab={x['task_id']:x for x in json.load(open('runs/b2/s3/per_level_ell_table.json')) if x.get('chosen')}
rows={}
for l in open('runs/b2/s3/per_level_repair_only.jsonl'):
    r=json.loads(l); t=r['task_id'].split('@')[0]; lv=int(r['task_id'].split('@L')[-1])
    if t in tab and int(tab[t]['level'])==lv: rows[t]=r
m=json.load(open('runs/b2/s3/p1b/mapping.json'))
res=json.load(open('runs/b2/s3/p11_prefix_gen_v2.json'))

def ctx(tid, fm, variant):
    r=rows[tid]; msgs=r['messages']; target=msgs[-1]['content']
    pref=msgs[:-1]
    if variant=='perturbed':
        import importlib.util as iu
        spec=iu.spec_from_file_location('p','scripts/p1_1_prefix_gen.py'); mod=iu.module_from_spec(spec); spec.loader.exec_module(mod)
        pm=[dict(x) for x in pref]; pm[-1]['content']=mod.perturb(pm[-1]['content']); pref=pm
    rec={'task_id':tid,'messages':pref+[{'role':'assistant','content':target}],'assistant_loss':r['assistant_loss']}
    it=SFTDataset([rec],tok,8192)[0]; lab=it['labels']; K,ok=_suffix_start(lab)
    ids=[int(x) for x in lab[K:] if int(x)!=-100]
    text=''.join(tok.decode([i]) for i in ids)
    pos=K+fm if fm is not None else None
    tokstr=tok.decode([int(lab[pos])]) if pos is not None else ''
    offs=[]; p=0
    for i in ids: offs.append(p); p+=len(tok.decode([i]))
    s=offs[fm] if fm is not None else 0; e=s+len(tokstr)
    if fm is not None:
        if '```' in text[max(0,s-3):e+3]: c='fence'
        else:
            line=text.rfind('\n',0,s)+1; seg=text[line:s]
            if seg.count('"')%2==1: c='string'
            elif re.match(r'[A-Za-z_][A-Za-z0-9_]*$',tokstr.strip()) and text[e:e+40].lstrip().startswith('('): c='api_name'
            elif re.match(r'[A-Za-z_][A-Za-z0-9_]*$',tokstr.strip()) and text[e:e+40].lstrip().startswith('='): c='arg_name'
            else: c='other'
    else: c=''
    return tokstr, c

out=[]
for t in sorted(res):
    v=res[t]; lv=int(tab[t]['level']); al=rows[t]['assistant_loss'][0]
    row_ok = f"{t}@L{lv}"
    o_tok,o_cls=ctx(t,v['orig']['first_mismatch'],'orig') if not v['orig']['exact'] else ('','')
    p_tok,p_cls=ctx(t,v['perturbed']['first_mismatch'],'perturbed') if not v['perturbed']['exact'] else ('','')
    out.append({'state':t,'train_level':lv,'scored_row':row_ok,'base':'merged_theta0',
        'orig_exact':v['orig']['exact'],'orig_nll':round(v['orig']['nll'],2),'orig_first':v['orig']['first_mismatch'],
        'orig_tok':o_tok,'orig_cls':o_cls,
        'pert_exact':v['perturbed']['exact'],'pert_nll':round(v['perturbed']['nll'],2),'pert_first':v['perturbed']['first_mismatch'],
        'pert_tok':p_tok,'pert_cls':p_cls,
        'final_loss':m[t]['final_loss_main'],'loss_mode':al.get('mode'),'loss_weight':round(al.get('weight',1.0),3)})
for x in out:
    print(f"{x['state']:12s} L{x['train_level']} row={x['scored_row']:16s} orig={str(x['orig_exact']):5s} nll={x['orig_nll']:7.2f} first={str(x['orig_first']):4s} tok={x['orig_tok']!r:12s} cls={x['orig_cls']:8s} | pert={str(x['pert_exact']):5s} nll={x['pert_nll']:7.2f} tok={x['pert_tok']!r:12s} cls={x['pert_cls']:8s} | loss={x['final_loss']:.5f} {x['loss_mode']}")
json.dump(out,open('runs/b2/s3/p01_e57_table.json','w'),ensure_ascii=False,indent=1)
