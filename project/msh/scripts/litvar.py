import re
NUM=re.compile(r'(?<![\w.])\d{2,}(?![\w.])')
QSTR=re.compile(r'"([^"\\]{1,40})"|\'([^\'\\]{1,40})\'')
EMAIL=re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+')

def code_block(content):
    i=content.find('```python'); j=content.rfind('```')
    return content[i:j] if i>=0 and j>i else content

def target_values(code):
    vals=set(NUM.findall(code)) | set(EMAIL.findall(code))
    for a,b in QSTR.findall(code):
        s=a or b
        if re.search(r'\d',s): vals.add(s)
    return [v for v in vals if v]

def variant_mapping(vals, v):
    m={}
    for x in vals:
        if NUM.fullmatch(x): m[x]=str(int(x)+7*v)
        elif EMAIL.fullmatch(x):
            loc,dom=x.rsplit('@',1); m[x]=f'{loc}v{v}@{dom}'
        else:
            m[x]=re.sub(r'\d+', lambda mm: str(int(mm.group(0))+7*v), x) if re.search(r'\d',x) else x+f'V{v}'
    return m

def _sub_text(text, old, new):
    if NUM.fullmatch(old):
        return re.sub(r'(?<![\w.])'+re.escape(old)+r'(?![\w.])', new, text)
    return text.replace(old,new)

def sub_all(text, mapping):
    for old in sorted(mapping, key=len, reverse=True):
        text=_sub_text(text, old, mapping[old])
    return text

def build(msgs, vals, v):
    m=variant_mapping(vals,v)
    pref=[]
    for msg in msgs[:-1]:
        mm=dict(msg); mm['content']=sub_all(str(mm.get('content') or ''),m); pref.append(mm)
    tgt=sub_all(str(msgs[-1].get('content') or ''),m)
    return pref,tgt
