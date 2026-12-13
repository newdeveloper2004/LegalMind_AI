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
import copy
arms=sys.argv[1]
with zipfile.ZipFile(out/'native-input.zip') as z:
 baseline=list(map(json.loads,z.open('v3-validation-requests.jsonl')))
principles=json.loads((out/'principles.json').read_bytes()) if 'C' in arms else {}
new=[]
lengths=[]
for arm in arms:
 for row,original in zip(copy.deepcopy(rows),baseline,strict=True):
  jid=row["judgment_id"]
  a=audit[jid]
  assert not set(a['ids'])&(val|test) and all(y<a['year'] for y in a['latest'])
  assert row['messages']==original['messages'] and row['reviewed_plan']==original['reviewed_plan']
  m=row['messages'][1]['content'].split('\n\nPRIOR JUDGMENTS')[0]
  refs=[]
  if arm=='A':
   m='CASE FACTS AND PROCEDURAL HISTORY:\n'+row['facts']+'\n\nDecide the current request.'
   row['response_format']['schema']['properties']['applicable_law']={'type':'array','items':{'type':'integer'},'maxItems':0}
  if arm=='C':
   refs=[dict(citation=f'P{i}',relevance=principles[k]['text']) for i,k in enumerate(a['ids'],1) if k in principles]
   assert refs or not a['ids']
   if refs:m+='\n\nPRIOR JUDGMENTS (analogies only). Apply relevant principles only.\n'+'\n'.join('['+v['citation']+'] '+v['relevance'] for v in refs)
  row['native']=[]
  for entry,(v3,v4) in zip(row['reviewed_plan'],original['native'],strict=True):
   user=json.loads(v4[1]['content'])
   user['precedents']=refs
   if arm=='A':
    user['facts']=row['facts']
    v3[0]['content']=v3[0]['content'].replace(' and statute excerpts','').replace('Use only supported numbered excerpts.','Return an empty applicable_law list.')
   else:assert user['facts'] in m
   v4[1]['content']=json.dumps(user,ensure_ascii=False,separators=(',',':'))
   v3[1]['content']=m+focus(entry)
   row['native'].append([v3,v4])
   for msg in (v3,v4):
    lengths.append(len(tok.apply_chat_template(msg,chat_template=template.decode(),add_generation_prompt=True,return_dict=False)))
  del row['messages'],row['facts']
  row['task']=arm
  new.append(row)
print(len(lengths),max(lengths))
assert len(lengths)==662*len(arms) and max(lengths)+2048<=5120
raw=b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in new)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),max_input_tokens=max(lengths),task_counts={arm:273 for arm in arms})
with zipfile.ZipFile(out/(arms+'-input.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('chat_template.jinja',template)
 z.writestr('inference-lock.json',json.dumps(lock))
