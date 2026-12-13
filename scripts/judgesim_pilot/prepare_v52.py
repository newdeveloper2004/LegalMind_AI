from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json
from transformers import AutoTokenizer
from action_vocab import VOCAB
art=Path('judge-simulation/artifacts')
p=art/'step957-v52-run'
old=art/'step957-v4-audit'
base=Path('output/finetune/judgesim')
with ZipFile(p/'train.zip') as z:
 system=json.loads(next(z.open('train.jsonl')))['messages'][0]
 training=sha256(z.read('lock.json')).hexdigest()
with ZipFile(old/'C-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 lock=json.loads(z.read('inference-lock.json'))
 assert sha256(raw).hexdigest()==lock['requests_sha256']
 template=z.read('chat_template.jinja')
 rows=list(map(json.loads,raw.splitlines()))
with ZipFile(old/'C-paired.zip') as z:
 preds=list(map(json.loads,z.open('structured-v3.jsonl')))
 assert len(preds)==273 and all(a['judgment_id']==b['judgment_id'] and b['requests_sha256']==lock['requests_sha256'] and len(b['outputs'])==len(a['reviewed_plan']) for a,b in zip(rows,preds,strict=True))
val={x['judgment_id'] for x in map(json.loads,(base/'val_meta.jsonl').open('rb'))}
assert {r['judgment_id'] for r in rows}==val
tok=AutoTokenizer.from_pretrained(art/'step957-pilot/checkpoint-957',local_files_only=True)
sizes=[]
for r in rows:
 for entry,pair in zip(r['reviewed_plan'],r['native'],strict=True):
  u=json.loads(pair[1][1]['content'])
  assert u['requests'][0]['requester']==entry['scope'] and u['requests'][0]['current_request']==entry['current_request']
  assert all(x['relevance'] in pair[0][1]['content'] for x in u['precedents'])
  pair[1][0]=system
  sizes.append(len(tok.apply_chat_template(pair[1],chat_template=template.decode(),add_generation_prompt=True,return_dict=False)))
assert len(sizes)==331 and max(sizes)<=3072,max(sizes)
raw=b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in rows)
lock.update(max_input_tokens=max(sizes),v4sha=training,baseline_sha=lock['requests_sha256'],requests_sha256=sha256(raw).hexdigest())
with ZipFile(p/'C-input.zip','w',ZIP_DEFLATED) as z:
 z.writestr('chat_template.jinja',template)
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('inference-lock.json',json.dumps(lock))
app=(art/'modal_C_compare.py').read_text().replace('structured-v4','structured-v52').replace('legalmind-step957-structured-v52','legalmind-step957-v52').replace('legalmind-v4-c','legalmind-v52-c').replace('step957-v4-audit','step957-v52-run').replace('checkpoint-0032','checkpoint-0037').replace('==32 and','==37 and').replace('==497','==586').replace(', "/mnt/v3": v3_volume','').replace(',("structured-v3",final)','')
app=app[:app.index('        with ZipFile(final) as package:')]+app[app.index('        paired = ART'):]
app=app[:app.index('                    import copy')]+'''                    fields=dict(id={"const":1},requester={"const":entry["scope"]},affected=string(180),reasoning=string(720),
                                formal_verdict={"enum":["Allowed","Dismissed","Partly allowed","Disposed with directions","Disposed as infructuous","Answered in negative","Insufficient evidence"]},
                                relief_extent={"enum":["full","partial","none","undetermined"]},
                                operative_actions=dict(type="array",items={"enum":'''+repr(list(VOCAB))+'''},minItems=1,maxItems=10),remedy=string(360))
                    schema=obj(dict(decisions=one(obj(fields))))
'''+app[app.index('                    body=dict'):]
(art/'modal_eval_v52.py').write_text(app)
print(max(sizes),lock['task_counts'])
