from pathlib import Path
import json,csv,zipfile,hashlib,collections,copy
p=Path('judge-simulation/artifacts/step957-v52-run/')
def read(n):return list(csv.DictReader((p/(n+'.csv')).open(encoding='utf-8-sig')))
v=[x for x in read('component-v52-requests') if x['run']=='V3']
r=[x for x in read('two-requests') if x['arm']=='facts']
a=[x for x in read('two-actions') if x['arm']=='facts' and x['hit']=='False']
meta={x['judgment_id']:x for x in map(json.loads,open('output/finetune/judgesim/val_meta.jsonl','rb'))}

with zipfile.ZipFile(p/'diagnostic-input.zip') as z:
 lock=json.loads(z.read('inference-lock.json'))
 template=z.read('chat_template.jinja')
 raw=z.read('v3-validation-requests.jsonl')
 assert hashlib.sha256(raw).hexdigest()==lock['requests_sha256']
 rows=[x for x in map(json.loads,raw.splitlines()) if x['task']=='remedy']
assert len(rows)==273 and {x['judgment_id'] for x in rows}==set(meta)
out=[]
for arm in ['verified','v3']:
 i=0
 for row in copy.deepcopy(rows):
  row['task']=arm
  for g in row['groups']:
   m=g['messages']
   m[0]['content']+=' Treat each supplied current_verdict as fixed for that request. Give the corresponding remedy without changing the verdict.'
   u=json.loads(m[1]['content'])
   for q in u['requests']:
    x=v[i];i+=1
    assert (row['judgment_id'],q['requester'],q['current_request'])==(x['id'],x['scope'],x['request'])
    q['current_verdict']=x['formal'] if arm=='verified' else x['pred_formal']
   m[1]['content']=json.dumps(u,ensure_ascii=False,separators=(',',':'))
  out.append(row)
 assert i==331
raw=b''.join((json.dumps(x)+'\n').encode() for x in out)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),task_counts=dict(verified=273,v3=273),max_input_tokens=lock['max_input_tokens']+400)
assert lock['max_input_tokens']<=3072
with zipfile.ZipFile(p/'cond-input.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('inference-lock.json',json.dumps(lock))
 z.writestr('chat_template.jinja',template)
s=(p.parent/'modal_diag_v52.py').read_text().replace('diagnostic','cond').replace('diag1-','cond1-').replace('len(rows)==819','len(rows)==546').replace('pool.map(predict, rows)','(resp for batch in (rows[:273],rows[273:]) for resp in pool.map(predict,batch))')
(p.parent/'modal_cond_v52.py').write_text(s)
print(lock['max_input_tokens'])