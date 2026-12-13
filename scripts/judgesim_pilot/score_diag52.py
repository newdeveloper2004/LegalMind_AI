from pathlib import Path
import json,csv,zipfile,re,hashlib
from collections import Counter,defaultdict
p=Path('judge-simulation/artifacts/step957-v52-run')
helpers=Path(__file__).with_name('score_pilot52.py').read_text()
exec(helpers[:helpers.index('out=[];act=[];summary={}')].replace("p=Path('judge-simulation/artifacts/step957-v4-audit')","old=Path('judge-simulation/artifacts/step957-v4-audit')").replace('p.parent/','old.parent/').replace("(p/'arms-remedies","(old/'arms-remedies"))
with zipfile.ZipFile(p/'diagnostic-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 sha=hashlib.sha256(raw).hexdigest()
 assert sha==json.loads(z.read('inference-lock.json'))['requests_sha256']
 rows=list(map(json.loads,raw.splitlines()))
with zipfile.ZipFile(p/'diagnostic-results.zip') as z:
 pred={(r['task'],r['judgment_id']):r for r in map(json.loads,z.open('structured-v52.jsonl'))}
assert len(pred)==819
ref=[x for x in csv.DictReader((p/'component-v52-requests.csv').open(encoding='utf-8-sig')) if x['run']=='V52']
def disp(t):
 return bool(re.search(r'\b(?:dismiss(?:ed|al|ing|es)?|reject(?:ed|ion|ing|s)?|declin(?:e|ed|ing)|den(?:y|ied|ial)|refus(?:e|ed|al))\b',t,re.I))
stats={};out=[];checks=[]
for arm in ['prior','verdict','remedy','native']:
 aa=[];groups=defaultdict(list);bad=0;mis=0;stops=Counter()
 for row in rows:
  if row['task']!=('native' if arm=='prior' else arm):continue
  j=row['judgment_id']
  assert j in val
  pr=pred[row['task'],j]
  assert pr['requests_sha256']==sha
  for g,o in zip(row['groups'],pr['outputs'],strict=True):
   stops[o['stop']]+=1
   qs=json.loads(g['messages'][1]['content'])['requests']
   try:
    dd=json.loads(o['raw'])['decisions']
    assert o['stop']=='stop' and [x['id'] for x in dd]==g['ids']
   except (ValueError,AssertionError,KeyError):
    bad+=1;dd=[{} for q in qs]
   for q,d in zip(qs,dd,strict=True):
    i=len(aa);r=ref[i]
    assert (j,q['requester'],q['current_request'])==(r['id'],r['scope'],r['request'])
    if arm=='prior':d=dict(formal_verdict=r['raw'],remedy=r['remedy'],relief_extent=r['native_extent'])
    if d.get('requester',q['requester'])!=q['requester']:mis+=1
    v=d.get('formal_verdict','').lower();t=d.get('remedy','')
    a=dict(arm=arm,index=i,jid=j,scope=q['requester'],request=q['current_request'],gold=r['formal'] if r['formal_hit'] else '',label=v,remedy=t,denial=disp(t),extent=d.get('relief_extent',''),truth_extent=r['extent'],requester=d.get('requester',''))
    aa.append(a);groups[j].append(a)
 assert len(aa)==331 and len(groups)==273
 sc=[x for x in aa if x['gold']]
 assert len(sc)==301
 s=stats[arm]=dict(bad_groups=bad,scope_mismatch=mis,stops=dict(stops))
 if arm!='remedy':
  s.update(labels=dict(Counter(x['label'] for x in aa)),correct=sum(x['gold']==x['label'] for x in sc),false_dismissals=sum(x['label']=='dismissed' and x['gold']!='dismissed' for x in sc),by_label={k:sum(x['label']==x['gold']==k for x in sc) for k in set(x['gold'] for x in sc)})
 if arm!='verdict':
  s.update(denial=sum(x['denial'] for x in aa),literal=sum(bool(re.search(r'\bdismiss\w*\b',x['remedy'],re.I)) for x in aa),denial_non_dismiss=sum(x['denial'] and x['gold']!='dismissed' for x in sc),empty=sum(not x['remedy'] for x in aa))
  hits=[]
  for x in targets:
   linked=[groups[x['judgment_id']][i] for i in x['indices']]
   assert [a['scope'] for a in linked]==x['requesters']
   for k in x['patterns']:
    if k in ('allow','dismiss','infructuous','moot_disposal'):continue
    hit=all(action(k,y['remedy']) for y in linked)
    hits.append(hit);checks.append(dict(arm=arm,id=x['judgment_id'],pattern=k,hit=hit,text=[y['remedy'] for y in linked]))
  assert len(hits)==123
  s['actions']=sum(hits)
 if arm in ('prior','native'):
  s.update(extent=sum(x['extent']==x['truth_extent']!='?' for x in aa),dismiss_full=sum(x['extent']=='full' and x['label']=='dismissed' for x in aa))
 print(arm,s)
 out+=aa
assert stats['prior']['correct']==155 and stats['prior']['actions']==27
for n,items in [('requests',out),('actions',checks)]:
 with (p/f'diagnostic-{n}.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
(p/'diagnostic-summary.json').write_text(json.dumps(stats,indent=2))
