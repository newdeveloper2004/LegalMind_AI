from pathlib import Path
import json,zipfile,hashlib
from transformers import AutoTokenizer
art=Path('judge-simulation/artifacts')
p=art/'step957-v52-run'
base=Path('output/finetune/judgesim')
m=json.loads((base/'structured_v5_2/manifest.json').read_bytes())
for n,h in m['held_out_sha256'].items():assert hashlib.sha256((base/n).read_bytes()).hexdigest()==h
meta={r['judgment_id']:r['case_type'] for r in map(json.loads,(base/'val_meta.jsonl').open('rb'))}
with zipfile.ZipFile(p/'train.zip') as z:system=json.loads(next(z.open('train.jsonl')))['messages'][0]['content']
with zipfile.ZipFile(p/'C-input.zip') as z:
 lock=json.loads(z.read('inference-lock.json'))
 template=z.read('chat_template.jinja')
 rows=list(map(json.loads,z.open('v3-validation-requests.jsonl')))
assert len(rows)==273 and set(meta)=={r['judgment_id'] for r in rows}
tok=AutoTokenizer.from_pretrained(art/'step957-pilot/checkpoint-957',local_files_only=True)
out=[];sizes=[]
for task,instruction in [('verdict','Predict only the formal verdict for each current court request from the pre-decision facts. Distinguish earlier rulings. Return JSON decisions in request order with id and formal_verdict.'),('remedy','Predict only the concrete remedy ordered for each current court request from the pre-decision facts. Distinguish earlier rulings. Return JSON decisions in request order with id and remedy. Do not invent deadlines, amounts or conditions.'),('native',system)]:
 for row in rows:
  jid=row['judgment_id']
  f=json.loads(row['native'][0][1][1]['content'])['facts'].split('\n\nSTATUTE EXCERPTS:')[0]
  assert f and 'STATUTE EXCERPTS:' not in f
  qs=[dict(id=i,proceeding=meta[jid] or 'Current proceeding',requester=e['scope'],affected=e['scope'],current_request=e['current_request']) for i,e in enumerate(row['reviewed_plan'],1)]
  groups=[]
  for i in range(0,len(qs),7):
   batch=qs[i:i+7]
   msgs=[dict(role='system',content=instruction),dict(role='user',content=json.dumps(dict(facts=f,requests=batch),ensure_ascii=False,separators=(',',':')))]
   sizes.append(len(tok.apply_chat_template(msgs,chat_template=template.decode(),add_generation_prompt=True,return_dict=False)))
   groups.append(dict(messages=msgs,ids=[e['id'] for e in batch]))
  out.append(dict(judgment_id=jid,task=task,groups=groups,max_tokens=2048))
assert max(sizes)<=3072
raw=b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in out)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),task_counts={x:273 for x in ['native','remedy','verdict']},max_input_tokens=max(sizes))
with zipfile.ZipFile(p/'diagnostic-input.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('inference-lock.json',json.dumps(lock))
 z.writestr('chat_template.jinja',template)
s=(art/'modal_eval_v52.py').read_text().replace('C-input','diagnostic-input').replace('C-paired','diagnostic-results').replace('C1-','diag1-').replace('v52-c-evaluation','v52-diagnostic').replace('len(rows)==273','len(rows)==819')
s=s.replace("for entry,formats in zip(row['reviewed_plan'],row['native'],strict=True):","for group in row['groups']:")
s=s.replace('id={"const":1},requester={"const":entry["scope"]}', 'id={"enum":group["ids"]},requester=string(200)').replace('schema=obj(dict(decisions=one(obj(fields))))','''if row['task']!='native':
                        fields={k:fields[k] for k in ['id','formal_verdict' if row['task']=='verdict' else 'remedy']}
                    size=len(group['ids'])
                    schema=obj(dict(decisions=dict(type="array",items=obj(fields),minItems=size,maxItems=size)))''').replace('messages=formats[int(v4)]','messages=group["messages"]')
(art/'modal_diag_v52.py').write_text(s)
print(len(out),max(sizes))