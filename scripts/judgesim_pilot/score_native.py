from score_diagnostics import DEST, OUT, DATA, index, evaluate
from audit_dismissals import normalize
import csv,json,re,random,sys
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile
folder=DEST.parent/'step957-v4-audit'
with ZipFile(folder/'native-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 expected=sha256(raw).hexdigest()
 assert expected==json.loads(z.read('inference-lock.json'))['requests_sha256']
 inputs=list(map(json.loads,raw.splitlines()))
refs=index(OUT/'validation/references.jsonl')
meta=index(DATA/'val_meta.jsonl')
gold=list(csv.DictReader((DEST/'normalized-verdicts.csv').open(encoding='utf-8-sig')))
assert len(gold)==331 and len(inputs)==len(refs)==273
assert sha256('\n'.join(r['judgment_id'] for r in inputs).encode()).hexdigest()=='496e97c9ab444528782449305fa61c0c5f50f756d376b4a553fd212c7001d5f8'
def practical(v,r):
 text=' '.join(r.lower().split())
 if not re.search(r'\b(no|not|refuse[ds]?|decline[ds]?|against|without)\b.{0,28}\b(remand|remit|send back)',text) and re.search(r'\b(remand(?:ed|ing)?(?! (?:in|to (?:custody|police)|of (?:accused|the accused)))|remit(?:ted)? (?:back|to)|sen[dt] back|return(?:ed)? to .{0,40}(?:court|tribunal)|(?:decid\w*|hear\w*|consider\w*|adjudicat\w*) (?:it |the matter )?afresh|fresh (?:decision|consideration|adjudication|determination|hearing)|retrial)\b',text) and not re.search(r'physical remand|judicial remand|police remand|remand (?:application|request|order) (?:is )?(?:dismissed|refused)',text):
  return 'remanded'
 if v in ('allowed','dismissed','disposed with directions') and re.search(r'\b(part(?:ly|ially) (?:allow|grant|accept)|(?:allow|grant|accept)(?:ed)? in part|(?:allow|grant|accept)(?:ed)? only (?:to|in)|(?:reduce|reduced|commute|commuted) (?:the )?(?:sentence|penalty|fine)|(?:sentence|penalty|fine) (?:is )?(?:reduced|commuted)|(?:modify|modified) (?:the )?(?:decree|sentence|order)|(?:allow|grant)\w*.{1,110}(?:remaining|rest|other).{0,50}(?:dismiss|reject|refuse))',text):
  return 'partly allowed'
 return v

def readmodel(z,name):
 predictions={r['judgment_id']:r for r in map(json.loads,z.open(name+'.jsonl'))}
 assert predictions.keys()==refs.keys()==meta.keys()
 answers=[]
 for i,row in enumerate(inputs):
  jid=row['judgment_id']
  p=predictions[jid]
  assert p['requests_sha256']==expected
  dispositions=[]
  for q,o in zip(row['reviewed_plan'],p['outputs'],strict=True):
   g=gold[len(answers)]
   assert (jid,q['scope'],q['current_request'])==(g['judgment_id'],g['scope'],g['request'])
   try:
    if o['stop']!='stop':raise ValueError()
    v4=name.endswith('4')
    d,=json.loads(o['raw'])['decisions' if v4 else 'dispositions']
    assert d['requester' if v4 else 'scope']==q['scope']
    v=normalize(d['verdict'].lower(),i)
    r=d['remedy']
    reason=d['reasoning']
   except (ValueError,KeyError,AssertionError):
    v='invalid';r=reason=''
   dispositions.append(dict(**q,remedy=r,verdict=v))
   pred=practical(v,r)
   answers.append(dict(case=i,judgment_id=jid,scope=q['scope'],request=q['current_request'],truth=g['normalized'],label=v,pred=pred,hit=pred==g['normalized'],remedy=r,reason=reason,tokens=o['tokens']))
  p.update(finish_reason='stop',raw=json.dumps(dict(dispositions=dispositions)))
 remedies=evaluate(inputs,predictions,refs)
 assert len(answers)==331
 return answers,remedies

def sims(answers):
 import torch
 from transformers import AutoTokenizer,AutoModel
 torch.set_num_threads(4)
 path=DEST.parent/'kaggle-sbert/extracted/index/sbert_model'
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModel.from_pretrained(path,local_files_only=True).eval()
 texts=[meta[x['judgment_id']]['key_holding'] for x in answers]+[re.split(r'(?i)\b(?:verdict|remedy)\s*:',x['reason'])[0].strip() for x in answers]
 batches=[]
 with torch.inference_mode():
  for i in range(0,len(texts),16):
   enc=tok(texts[i:i+16],padding=True,truncation=True,max_length=512,return_tensors='pt')
   h=model(**enc).last_hidden_state
   batches.append(torch.nn.functional.normalize((h*enc.attention_mask.unsqueeze(-1)).sum(1)))
 x,y=torch.cat(batches).chunk(2)
 for a,s in zip(answers,(x*y).sum(1).tolist()):a['similarity']=s if a['reason'].strip() else 0

names=['structured-v3','structured-v4']
with ZipFile(folder/'native-paired.zip') as z:
 results=[readmodel(z,n) for n in names]
rng=random.Random(957)
sample=rng.sample(range(273),24)
blind=[]
for i in sample:
 j=next(j for j,a in enumerate(results[0][0]) if a['case']==i)
 a,b=[x[0][j] for x in results]
 reverse=rng.randrange(2)
 blind.append(dict(case=i,row=j,reverse=reverse,holding=meta[a['judgment_id']]['key_holding'],request=a['request'],reasons=[a['reason'],b['reason']][::1-2*reverse]))
(folder/'blind.json').write_text(json.dumps(blind,ensure_ascii=False),encoding='utf8')
sims(results[0][0]+results[1][0])
summary={}
for name,(answers,remedies) in zip(names,results):
 eligible=[a for a in answers if a['truth']!='unresolved']
 groups={j:[x for x in answers if x['judgment_id']==j] for j in refs}
 sim=sum(sum(x['similarity'] for x in v)/len(v) for v in groups.values())/273
 stats=dict(scored=len(eligible),correct=sum(x['hit'] for x in eligible),label_only=sum(x['label']==x['truth'] for x in eligible),invalid=sum(x['label']=='invalid' for x in answers),max_tokens=max(x['tokens'] for x in answers),similarity=sim,
 false_dismissals=sum(x['pred']=='dismissed' and not x['hit'] for x in eligible),
 per_label={label:[sum(x['hit'] for x in eligible if x['truth']==label),n] for label,n in Counter(x['truth'] for x in eligible).items()},
 remedies=sum(x['hit'] for x in remedies),scoped=sum(x['hit'] and x['scoped'] for x in remedies))
 summary[name]=stats
 print(name,stats)
def grams(text):
 words=re.findall(r'\w+',text.lower())
 return set(zip(*(words[i:] for i in range(12))))
overlaps=[]
for n,(answers,_) in zip(names,results):
 for x in answers:
  msg=inputs[x['case']]['messages'][1]['content'].partition('\n\nPRIOR JUDGMENTS')
  common=grams(msg[2])-grams(msg[0])
  for field in ('reason','remedy'):
   matches=common&grams(x[field])
   if matches: overlaps.append(dict(model=n,case=x['case'],judgment_id=x['judgment_id'],scope=x['scope'],field=field,match=' '.join(min(matches)),text=x[field]))
 summary[n]['overlaps']=dict(Counter(r['field'] for r in overlaps if r['model']==n))
(folder/'overlaps.json').write_text(json.dumps(overlaps,indent=2))
with (folder/'native-requests.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 keys=['label','pred','reason','similarity','remedy','tokens']
 w.writerow(['id','scope','request','truth','holding']+[n+'_'+k for n in names for k in keys])
 for a,b in zip(results[0][0],results[1][0]):
  w.writerow([a['judgment_id'],a['scope'],a['request'],a['truth'],meta[a['judgment_id']]['key_holding']]+[x[k] for x in (a,b) for k in keys])
for i,label in enumerate(['verdict','remedy']):
 pairs=list(zip(results[0][i],results[1][i],strict=True))
 summary[label]=dict(gains=sum(not x['hit'] and y['hit'] for x,y in pairs),losses=sum(x['hit'] and not y['hit'] for x,y in pairs))
(folder/'native-comparison.json').write_text(json.dumps(summary,indent=2))
(folder/'native-remedy.json').write_text(json.dumps({name:r[1] for name,r in zip(names,results)},indent=2))
