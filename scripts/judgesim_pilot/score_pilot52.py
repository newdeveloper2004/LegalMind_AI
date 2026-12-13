"""Validation-only component audit. Run from repo root after score_arms.py."""
import json,csv,zipfile,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from score_diagnostics import matches
from action_vocab import canonical
# Legacy validation references are sparse. Keep exact detail predicates even
# when reporting them under a shared action family. Never infer unlisted negatives.
DETAILS={
 'produce_documents':'direction','fresh_committee':'direction',
 '325,?000':'financial_relief','not confirmed|negative':'decline_death_confirmation',
 'compulsory retirement':'modification','(?:10|ten) years':'modification',
 'imprisonment for life|life imprisonment':'modification',
 'life imprisonment|imprisonment for life':'modification',
 'convict':'convict'}
def family(pattern):
 return canonical([DETAILS.get(pattern,pattern)])[0]
p=Path('judge-simulation/artifacts/step957-v4-audit')
gold=list(csv.DictReader((p.parent/'step957-scope-run/normalized-verdicts.csv').open(encoding='utf-8-sig')))
targets=json.loads((p/'arms-remedies.json').read_bytes())['C3']
val={x['judgment_id'] for x in map(json.loads,Path('output/finetune/judgesim/val_meta.jsonl').read_bytes().splitlines())}
assert len(val)==273 and len(gold)==331 and len(targets)==234
def formal(v,i):
 v=v.lower()
 if v=='acquitted':
  if i in (4,111,172,181,289,301,324):return 'dismissed'
  return 'allowed' if re.search('convict|sentence|criminal|seek acquittal',gold[i]['request'],re.I) else v
 if v.startswith('bail ') and 'bail' in gold[i]['request'].lower():
  cancel=i in (59,124,240)
  if v=='bail cancelled':return 'allowed' if cancel else v
  if not cancel:return 'allowed' if v=='bail granted' else 'dismissed'
 return v
def extent(v,text):
 if v=='dismissed':return 'none'
 if v in ('partly allowed','order modified') or re.search(r'\b(part(?:ly|ially) (?:allow|grant)|(?:allowed|granted) in part|(?:reduce|commute) the sentence|(?:sentence|penalty) (?:is )?(?:reduced|commuted))',text,re.I):return 'partial'
 if v=='allowed':return 'full'
 return '?'
def remedy_extent(t,i):
 # Infer expressed relief independently of the generated verdict.
 t=' '.join(t.lower().split())
 if extent('',t)=='partial' or re.search(r'\b(?:partly|partially|only to the extent|to the extent of|modified to|except for)\b',t):return 'partial'
 if re.search(r'\b(?:dismiss(?:ed)?|reject(?:ed)?|denied|refused)\b',t):
  return 'none' if not re.search(r'\b(?:set aside|grant|allow|remand|acquit)\b',t) else '?'
 if re.search(r'\b(?:not|never|without)\b.{0,25}(?:allow|grant|acquit|set aside)',t):return '?'
 if re.search(r'\bacquit(?:ted)?\b',t):return extent(formal('acquitted',i),'')
 if re.search(r'\b(?:bail|surety bonds?)\b',t) and re.search(r'grant|admit|release',t):return extent(formal('bail granted',i),'')
 if re.search(r'\b(?:allow(?:ed)?|grant(?:ed)?) (?:the |this )?(?:current request|appeal|petition|application|revision)|(?:petition|appeal|request|application) (?:is |was |stands )?(?:hereby )?(?:allowed|granted)\b',t):return 'full'
 if 'set aside' in t and re.search('challenge|contest|set aside',gold[i]['request'],re.I):return 'full'
 return '?'
def remand(t):
 t=' '.join(t.lower().split())
 if re.search(r'\b(no|not|without|refus\w*|declin\w*)\b.{0,50}(remand|remit|reconsider|afresh|send back)|(?:physical|police|judicial|custodial) remand|remand (?:to|in) (?:police|custody|jail)|remand (?:application|request)|remand.{0,12}(?:refused|denied|dismissed)',t):return False
 return bool(re.search(r'\b(remand(?:ed|ing)?|(?:remit(?:ted)?|return(?:ed)?|sen[dt] back) (?:the )?(?:matter|case|appeal|suit|petition|application|proceedings)|(?:decid\w*|hear\w*|adjudicat\w*|consider\w*|examin\w*|determin\w*)\b[^.;]{0,100}\bafresh|fresh (?:decision|adjudication|determination|hearing|consideration)|retrial|(?:direct|order|require|instruct)\w* [^.;]{1,100}to reconsider)\b',t))
def action(k,t):
 if k=='remand':return remand(t)
 if k=='modification' and re.search(r'\b(?:reduce|commute|amend|modify) the (?:sentence|penalty|decree|condition)',t,re.I):return True
 return bool(matches(t,[k]))
assert remand('direct the Special Judge to decide the application afresh') and remand('direct the SHO to reconsider the matter afresh')
assert not any(map(remand,['Do not remand the case','Order physical remand','Remit the money to court','Dismiss the remand application']))
out=[];act=[];summary={}
def score(a):
 a=[x for x in a if x!='']
 return [sum(a),len(a)]
dest=p.parent/'step957-v52-run'
for run in ['V3','V52']:
 folder=p if run=='V3' else dest
 file='C';arm='C'
 with zipfile.ZipFile(folder/(file+'-input.zip')) as z:
  data=z.read('v3-validation-requests.jsonl')
  sha=hashlib.sha256(data).hexdigest()
  assert sha==json.loads(z.read('inference-lock.json'))['requests_sha256']
  prompts=[x for x in map(json.loads,data.splitlines()) if x['task']==('scope_simulation' if arm=='D' else arm)]
 assert len(prompts)==273 and {x['judgment_id'] for x in prompts}==val
 for model in [run[1:]]:

  with zipfile.ZipFile(folder/(file+'-paired.zip')) as z:
   pred=[x for x in map(json.loads,z.open('structured-v'+model+'.jsonl')) if x['task']==prompts[0]['task']]
  assert len(pred)==273
  lookup={x['judgment_id']:x for x in pred}
  req=[];byid=defaultdict(list);checks=[]
  for row in prompts:
   jid=row['judgment_id'];pr=lookup[jid]
   assert pr['requests_sha256']==sha
   for a,o in zip(row['reviewed_plan'],pr['outputs'],strict=True):
    i=len(req);g=gold[i]
    d,=json.loads(o['raw'])['dispositions' if model=='3' else 'decisions']
    if run=='V52':
     d.update(scope=d['requester'],verdict=d['formal_verdict'])
     assert d['id']==1 and d['operative_actions']
    assert o['stop']=='stop' and jid==g['judgment_id'] and a['scope']==g['scope']==d.get('scope',d.get('requester')) and a['current_request']==g['request']
    f=formal(g['reviewed'],i);v=formal(d['verdict'],i);t=d['remedy']
    ok=g['normalized']!='unresolved'
    e=extent(f,'') if ok else '?';b=remedy_extent(t,i)
    if b=='?' and v in ('partly allowed','order modified'):b='partial'
    r=dict(run=run,index=i,id=jid,scope=g['scope'],request=g['request'],reviewed=g['reviewed'],formal=f,raw=d['verdict'],pred_formal=v,formal_hit=int(f==v) if ok else '',extent=e,pred_extent=b,extent_hit=int(e==b) if e!='?' else '',remedy=t,return_target=int(g['normalized']=='remanded') if ok else '',return_detected=int(remand(t)))
    r.update(native_extent=d.get('relief_extent',''),native_tags=json.dumps(d.get('operative_actions',[])),reasoning=d['reasoning'],affected=d.get('affected',''),tokens=o['tokens'])
    req.append(r);byid[jid].append(r)
  assert len(req)==331
  for x in targets:
   linked=[byid[x['judgment_id']][i] for i in x['indices']]
   assert [y['scope'] for y in linked]==x['requesters'] and linked
   for k in x['patterns']:
    if k in ('allow','dismiss','infructuous','moot_disposal'):continue
    checks.append(dict(run=run,id=x['judgment_id'],target=x['target_index'],action=family(k),predicate=k,affected=x['affected_interest'],requesters=json.dumps(x['requesters']),hit=int(all(action(k,y['remedy']) for y in linked)),text=json.dumps([y['remedy'] for y in linked])))
  out+=req;act+=checks
  stats={k:score(x[k+'_hit'] for x in req) for k in ('formal','extent')}
  stats['extent_unknown']=sum(x['extent']!='?' and x['pred_extent']=='?' for x in req)
  assert len(req)==331 and len(checks)==123 and stats['formal'][1]==301 and stats['extent'][1]==289
  stats['by_predicate']={k:score(x['hit'] for x in checks if x['predicate']==k) for k in sorted(set(x['predicate'] for x in checks))}
  stats['actions']=score(x['hit'] for x in checks)
  stats['returns']=score(x['return_detected'] for x in req if x['return_target']==1)
  stats['partial']=score(x['extent_hit'] for x in req if x['extent']=='partial')
  stats['directions']=score(x['formal_hit'] for x in req if x['formal']=='disposed with directions')
  stats['extra_return_flags']=sum(x['return_detected'] for x in req if x['return_target']==0)
  stats['native_extent']=sum(x['native_extent']==x['extent'] and x['extent']!='?' for x in req) if run=='V52' else None
  stats['false_dismissals']=sum(x['formal_hit']==0 and x['pred_formal']=='dismissed' for x in req)
  stats['verdict_counts']=dict(Counter(x['pred_formal'] for x in req))
  stats['max_tokens']=max(x['tokens'] for x in req)
  print(run,{k:v for k,v in stats.items() if k!='by_predicate'})
  stats['by_action']={k:score(x['hit'] for x in checks if x['action']==k) for k in sorted(set(x['action'] for x in checks))}
  summary[run]=stats
for key,items in [('requests',out),('actions',act)]:
 with (dest/f'component-v52-{key}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
(dest/'component-v52-summary.json').write_text(json.dumps(summary,indent=2))

old=json.loads((p/'component-v52-summary.json').read_bytes())['C3']
assert all(summary['V3'][k]==v for k,v in old.items())
assert len(out)==662 and len(act)==246
pairs={}
for arr,n,keys in [(out,331,['formal_hit','extent_hit']),(act,123,['hit'])]:
 for key in keys:
  both=list(zip(arr[:n],arr[n:],strict=True))
  assert all(x['id']==y['id'] and x.get('scope')==y.get('scope') and x.get('predicate')==y.get('predicate') for x,y in both)
  pairs[key]=dict(gained=sum(x[key]==0 and y[key]==1 for x,y in both),lost=sum(x[key]==1 and y[key]==0 for x,y in both))
print(pairs)
(dest/'pairs.json').write_text(json.dumps(pairs,indent=2))
