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

import re,ast
def save(n,l):
 with (p/('four-'+n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(l[0]));w.writeheader();w.writerows(l)
facts={x['judgment_id']:json.loads(x['groups'][0]['messages'][1]['content'])['facts'] for x in rows}
details=json.loads(Path('scripts/judgesim_pilot/website_remedy_targets.json').read_bytes())
norm=list(csv.DictReader((p.parent/'step957-scope-run/normalized-verdicts.csv').open(encoding='utf-8-sig')))
checks=read('hybrid-checks')
for i,x in enumerate(v):
 assert x['id']==norm[i]['judgment_id']
 x['tags']=['remand'] if norm[i]['normalized']=='remanded' else []
for c in checks:
 k=c['pattern']
 tag={'325,?000':'financial adjustment','not confirmed|negative':'decline death confirmation','fresh_committee':'direction','cross_examination':'direction','produce_documents':'direction','compulsory retirement':'modify penalty'}.get(k,k)
 if 'years' in k or 'imprisonment' in k:tag='sentence modification'
 for i in ast.literal_eval(c['indices']):v[int(i)]['tags'].append(tag)
audit=[];det=[]
for j,f in facts.items():
 qs=[x for x in v if x['id']==j]
 u=f+' '+' '.join(x['request'] for x in qs)
 for k,t,rx in details.get(j,[]):
  match=re.search(rx,u,re.I)
  det.append(dict(id=j,kind=k,target=t,found=bool(match),evidence=u[max(0,match.start()-50):match.end()+50] if match else ''))
 audit.append(dict(id=j,words=len(f.split()),requests=len(qs),named_scope_in_facts=sum(x['scope'].lower() in f.lower() for x in qs),return_cue=bool(re.search(r'\b(remand\w*|afresh|reconsider\w*|rehear\w*)\b',u,re.I)),return_target=any('remand' in x['tags'] for x in qs),detail_checks=len(details.get(j,[])),facts=f))
save('inputs',audit);save('details',det)
print(len(audit),collections.Counter((x['kind'],x['found']) for x in det),collections.Counter((x['return_target'],x['return_cue']) for x in audit),sum(bool(x['tags']) for x in v))
out=[]
for arm in ['action']:
 i=0
 for row in copy.deepcopy(rows):
  row['task']=arm
  for g in row['groups']:
   m=g['messages']
   m[0]['content']+=' Treat each supplied action_type as fixed for that request. Give the corresponding remedy including destination, timing and conditions if supported.'
   u=json.loads(m[1]['content'])
   for q in u['requests']:
    x=v[i];i+=1
    assert (row['judgment_id'],q['requester'],q['current_request'])==(x['id'],x['scope'],x['request'])
    q['current_verdict']=sorted(set(x['tags'])) or [dict(allowed='grant request',dismissed='deny request').get(x['formal'],x['formal'])]
   m[1]['content']=json.dumps(u,ensure_ascii=False,separators=(',',':'))
  out.append(row)
 assert i==331
raw=b''.join((json.dumps(x)+'\n').encode() for x in out)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),task_counts=dict(action=273),max_input_tokens=lock['max_input_tokens']+400)
assert lock['max_input_tokens']<=3072
with zipfile.ZipFile(p/'act-input.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('inference-lock.json',json.dumps(lock))
 z.writestr('chat_template.jinja',template)
s=(p.parent/'modal_diag_v52.py').read_text().replace('diagnostic','act').replace('diag1-','act1-').replace('len(rows)==819','len(rows)==273').replace('pool.map(predict, rows)','(resp for batch in (rows[:273],rows[273:]) for resp in pool.map(predict,batch))')
(p.parent/'modal_act_v52.py').write_text(s)
print(lock['max_input_tokens'])