from pathlib import Path
import json,csv,zipfile,re,hashlib
from collections import Counter,defaultdict
p=Path('judge-simulation/artifacts/step957-v52-run')
helpers=Path(__file__).with_name('score_pilot52.py').read_text()
exec(helpers[:helpers.index('out=[];act=[];summary={}')].replace("p=Path('judge-simulation/artifacts/step957-v4-audit')","old=Path('judge-simulation/artifacts/step957-v4-audit')").replace('p.parent/','old.parent/').replace("(p/'arms-remedies","(old/'arms-remedies"))
with zipfile.ZipFile(p/'act-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 sha=hashlib.sha256(raw).hexdigest()
 assert sha==json.loads(z.read('inference-lock.json'))['requests_sha256']
 rows=list(map(json.loads,raw.splitlines()))
with zipfile.ZipFile(p/'act-results.zip') as z:
 pred={(x['task'],x['judgment_id']):x for x in map(json.loads,z.open('structured-v52.jsonl'))}

import ast

def save(n,l):
 with (p/('four-'+n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(l[0]));w.writeheader();w.writerows(l)

def read(n):return list(csv.DictReader((p/(n+'.csv')).open(encoding='utf-8-sig')))
v=read('cond-requests')
assert len(pred)==273
i=0
for x in rows:
 j=x['judgment_id'];o=pred['action',j]
 assert o['requests_sha256']==sha and j in val
 for g,y in zip(x['groups'],o['outputs'],strict=True):
  dd=json.loads(y['raw'])['decisions']
  assert y['stop']=='stop' and [d['id'] for d in dd]==g['ids']
  for q,d in zip(json.loads(g['messages'][1]['content'])['requests'],dd,strict=True):
   z=v[i];i+=1
   assert (j,q['requester'],q['current_request'])==(z['id'],z['scope'],z['request'])
   z['action_type']=q['current_verdict'];z['action']=d['remedy']
assert i==331
save('outputs',v)
checks=read('hybrid-checks')
details=json.loads(Path('scripts/judgesim_pilot/website_remedy_targets.json').read_bytes())
detail=read('four-details');m=read('four-models')
for arm in ['base','verified','action']:
 for c in checks:
  c[arm]=all(action(c['pattern'],v[int(t)][arm]) for t in ast.literal_eval(c['indices']))
 print(arm,sum(x[arm] for x in checks),sum(x[arm] for x in checks if x['pattern']=='remand'))
 for x in detail:
  rx=next(rx for k,t,rx in details[x['id']] if (k,t)==(x['kind'],x['target']))
  x[arm]=any(re.search(rx,y[arm],re.I) for y in v if y['id']==x['id'])
 print(Counter(x['kind'] for x in detail if x[arm]),Counter(x['found'] for x in detail if x[arm]))
save('detail-results',detail);save('action-results',checks)
print(Counter((x['base'],x['action']) for x in detail))
print([(x['id'],x['target']) for x in detail if x['action']])
