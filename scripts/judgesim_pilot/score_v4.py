from score_diagnostics import DEST, OUT, index, evaluate
from audit_dismissals import normalize
from collections import Counter
import csv,json,sys
from hashlib import sha256
from zipfile import ZipFile
folder=DEST.parent/'step957-v4-audit'
with ZipFile(folder/'paired-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 expected=sha256(raw).hexdigest()
 assert expected==json.loads(z.read('inference-lock.json'))['requests_sha256']
 inputs=list(map(json.loads,raw.splitlines()))
refs=index(OUT/'validation/references.jsonl')
gold=list(csv.DictReader((DEST/'normalized-verdicts.csv').open(encoding='utf-8-sig')))
assert len(gold)==331 and len(inputs)==len(refs)==273
results={}
dry='--dry' in sys.argv
with ZipFile(DEST/'rerank-v1.zip' if dry else folder/'v4-paired.zip') as z:
 for name in (['structured-v3-rerank'] if dry else ['structured-v3','structured-v4']):
  predictions={r['judgment_id']:r for r in map(json.loads,z.open(name+'.jsonl'))}
  assert predictions.keys()==refs.keys()
  invalid=[]
  answers=[]
  for i,row in enumerate(inputs):
   jid=row['judgment_id']
   p=predictions[jid]
   assert dry or p['requests_sha256']==expected
   if p['finish_reason']!='stop':
    invalid.append(jid)
    p.update(finish_reason='stop',raw=json.dumps({'dispositions':[dict(**q,verdict='invalid',remedy='') for q in row['reviewed_plan']]}))
   for d in json.loads(p['raw'])['dispositions']:
    g=gold[len(answers)]
    assert (jid,d['scope'],d['current_request'])==(g['judgment_id'],g['scope'],g['request'])
    v=normalize(d['verdict'].lower(),i)
    answers.append(dict(judgment_id=jid,scope=d['scope'],request=d['current_request'],truth=g['normalized'],pred=v,hit=g['normalized']==v,remedy=d['remedy']))
  assert len(answers)==331
  remedies=evaluate(inputs,predictions,refs)
  eligible=[a for a in answers if a['truth']!='unresolved']
  groups={j:[x for x in eligible if x['judgment_id']==j] for j in refs}
  stats=dict(cases=len(inputs),invalid=invalid,requests=len(answers),scored=len(eligible),
    correct=sum(x['hit'] for x in eligible),scored_cases=sum(bool(v) for v in groups.values()),
    case_correct=sum(bool(v) and all(x['hit'] for x in v) for v in groups.values()),
    dismissed=sum(x['pred']=='dismissed' for x in eligible),
    false_dismissals=sum(x['pred']=='dismissed' and not x['hit'] for x in eligible),
    per_label={label:[sum(x['hit'] for x in eligible if x['truth']==label),n] for label,n in Counter(x['truth'] for x in eligible).items()},
    remedies=sum(x['hit'] for x in remedies),scoped=sum(x['hit'] and x['scoped'] for x in remedies))
  print(name,stats)
  results[name]=(stats,eligible,remedies,answers)
if not dry:
 a,b=results.values()
 summary={k:v[0] for k,v in results.items()}
 for idx,label in [(1,'verdict'),(2,'remedy')]:
  pairs=list(zip(a[idx],b[idx],strict=True))
  assert all(x['judgment_id']==y['judgment_id'] for x,y in pairs)
  summary[label]=dict(gains=sum(not x['hit'] and y['hit'] for x,y in pairs),losses=sum(x['hit'] and not y['hit'] for x,y in pairs))
 print(summary['verdict'],summary['remedy'])
 (folder/'comparison.json').write_text(json.dumps(summary,indent=2))
 with (folder/'requests.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.writer(f)
  writer.writerow(['judgment_id','scope','request','reference','V3','V4','V3 remedy','V4 remedy'])
  for x,y in zip(a[3],b[3],strict=True):writer.writerow([x['judgment_id'],x['scope'],x['request'],x['truth'],x['pred'],y['pred'],x['remedy'],y['remedy']])
 (folder/'remedy_checks.json').write_text(json.dumps({k:v[2] for k,v in results.items()},indent=2))
