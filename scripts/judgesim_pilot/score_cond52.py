import ast
from pathlib import Path
import json,csv,zipfile,re,hashlib
from collections import Counter,defaultdict
p=Path('judge-simulation/artifacts/step957-v52-run')
helpers=Path(__file__).with_name('score_pilot52.py').read_text()
exec(helpers[:helpers.index('out=[];act=[];summary={}')].replace("p=Path('judge-simulation/artifacts/step957-v4-audit')","old=Path('judge-simulation/artifacts/step957-v4-audit')").replace('p.parent/','old.parent/').replace("(p/'arms-remedies","(old/'arms-remedies"))
with zipfile.ZipFile(p/'cond-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 sha=hashlib.sha256(raw).hexdigest()
 assert sha==json.loads(z.read('inference-lock.json'))['requests_sha256']
 rows=list(map(json.loads,raw.splitlines()))
with zipfile.ZipFile(p/'cond-results.zip') as z:
 pred={(x['task'],x['judgment_id']):x for x in map(json.loads,z.open('structured-v52.jsonl'))}
assert len(pred)==546
def read(n):return list(csv.DictReader((p/(n+'.csv')).open(encoding='utf-8-sig')))
v=[x for x in read('component-v52-requests') if x['run']=='V3']
base=[x for x in read('two-requests') if x['arm']=='facts']
checks=read('hybrid-checks')
assert len(checks)==123
def save(n,items):
 with (p/('cond-'+n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
stats={}
for arm in ['base','verified','v3']:
 i=0;bad=0
 for row in rows:
  if row['task']!=('verified' if arm=='base' else arm):continue
  j=row['judgment_id'];pr=pred[row['task'],j]
  assert j in val and pr['requests_sha256']==sha
  for g,o in zip(row['groups'],pr['outputs'],strict=True):
   try:
    dd=json.loads(o['raw'])['decisions']
    assert o['stop']=='stop' and [x['id'] for x in dd]==g['ids']
   except (ValueError,KeyError,AssertionError):
    bad+=1;dd=[{'remedy':''} for _ in g['ids']]
   for q,d in zip(json.loads(g['messages'][1]['content'])['requests'],dd,strict=True):
    x=v[i]
    assert (j,q['requester'],q['current_request'])==(x['id'],x['scope'],x['request'])
    assert q['current_verdict']==x['pred_formal' if arm=='v3' else 'formal']
    x[arm]=base[i]['remedy'] if arm=='base' else d['remedy']
    i+=1
 assert i==331
 metrics=defaultdict(list)
 for c in checks:
  linked=[v[int(k)] for k in ast.literal_eval(c['indices'])]
  hit=all(action(c['pattern'],x[arm]) for x in linked)
  if arm=='base':assert hit==(c['hit']=='True')
  c[arm+'_pass']=hit
  c[arm+'_outputs']=[x[arm] for x in linked]
  metrics['all'].append(hit)
  metrics['original_misses' if c['hit']=='False' else 'original_hits'].append(hit)
  metrics[c['pattern']].append(hit)
  if all(x['formal_hit'] for x in linked):
   right=all(x['formal_hit']=='1' for x in linked)
   metrics['correct_v3' if right else 'incorrect_v3'].append(hit)
   metrics['eligible'].append(hit)
   metrics['joint'].append(hit and (arm=='verified' or right))
 stats[arm]={k:[sum(t),len(t)] for k,t in metrics.items()}
 stats[arm]['invalid_groups']=bad
 stats[arm]['empty']=sum(not x[arm] for x in v)
 print(arm,{k:t for k,t in stats[arm].items() if not isinstance(t,list) or t[1]>=6})
save('checks',checks);save('requests',v)
(p/'cond-summary.json').write_text(json.dumps(stats,indent=2))