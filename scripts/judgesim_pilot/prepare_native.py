from pathlib import Path
import json,zipfile,hashlib,re
from transformers import AutoTokenizer
import sys
art=Path(__file__).resolve().parents[2]/'judge-simulation/artifacts'
sys.path.insert(0,str(art.parent/'judge_sim/agents'))
from request_plan import focus
out=art/'step957-v4-audit'
data=art.parents[1]/'output/finetune/judgesim'
with zipfile.ZipFile(out/'paired-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 lock=json.loads(z.read('inference-lock.json'))
 template=z.read('chat_template.jinja')
assert hashlib.sha256(raw).hexdigest()==lock['requests_sha256']=='22f50b9d6075fd762c4e9afaaf16667e88f69ff68746d1bf744e3de1d6214d96'
with zipfile.ZipFile(out/'v4-upload.zip') as z:
 system=json.loads(next(z.open('train.jsonl')))['messages'][0]
 for f,h in json.loads(z.read('lock.json'))['held_out_sha256'].items():assert hashlib.sha256((data/f).read_bytes()).hexdigest()==h
tok=AutoTokenizer.from_pretrained(art/'step957-pilot/checkpoint-957',local_files_only=True)
rows=list(map(json.loads,raw.splitlines()))
def ids(s):return {json.loads(x)['judgment_id'] for x in (data/(s+'_meta.jsonl')).read_bytes().splitlines()}
val,test=ids('val'),ids('test')
assert len(val)==len(rows)==273 and len(test)==284 and val.isdisjoint(test) and {r['judgment_id'] for r in rows}==val
audit=json.loads((art/'step957-scope-run/rerank-audit.json').read_bytes())
lengths=[]
for row in rows:
 a=audit[row['judgment_id']]
 assert not set(a['ids'])&(val|test) and all(y<a['year'] for y in a['latest'])
 m=row['messages'][1]['content']
 parts=re.split(r'\n\[P\d+\] ',m)
 assert len(parts)-1==len(a['ids'])
 facts=parts[0].split('\n\nPRIOR JUDGMENTS')[0].removeprefix('CASE FACTS AND PROCEDURAL HISTORY:\n').removesuffix('\n\nDecide the current request.')
 refs=[]
 for block in parts[1:]:
  title,_,passage=block.partition('\n')
  refs.append(dict(citation=title.strip(),relevance=passage.strip()))
 row['native']=[]
 for entry in row['reviewed_plan']:
  q=dict(id=1,requester=entry['scope'],affected=entry['scope'],current_request=entry['current_request'])
  user=dict(facts=facts,requests=[q],analogies=[],precedents=refs)
  v4=[system,dict(role='user',content=json.dumps(user,ensure_ascii=False,separators=(',',':')))]
  v3=[dict(role='system',content=row['messages'][0]['content']+' Include reasoning for the decision.'),dict(role='user',content=m+focus(entry))]
  row['native'].append([v3,v4])
  for msg in (v3,v4):
   lengths.append(len(tok.apply_chat_template(msg,chat_template=template.decode(),add_generation_prompt=True,return_dict=False)))
print(len(lengths),max(lengths))
assert len(lengths)==662 and max(lengths)+2048<=5120
raw=b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in rows)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),max_input_tokens=max(lengths))
with zipfile.ZipFile(out/'native-input.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('chat_template.jinja',template)
 z.writestr('inference-lock.json',json.dumps(lock))
