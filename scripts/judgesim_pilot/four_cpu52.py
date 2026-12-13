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

from collections import Counter
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
b=Path('output/finetune/judgesim')
q=p.parent/'step957-scope-run'
def label(s):
 s=s.lower().replace('_',' ')
 if 'dismiss' in s:return 'dismissed'
 if 'partly' in s or 'modified' in s:return 'partly allowed'
 if s=='disposed with directions':return s
 if 'remand' in s:return 'remanded'
 if 'allowed' in s or 'accepted' in s or s=='acquitted':return 'allowed'
 return ''
d=json.loads((q/'rerank-audit.json').read_bytes())
pred={}
for x in map(json.loads,zipfile.ZipFile(q/'rerank.zip').open('v3-validation-requests.jsonl')):
 j=x['judgment_id'];o=d[j]
 assert not set(o['ids'])&set(meta) and all(y<o['year'] for y in o['latest'])
 labels=[label(t) for t in re.findall(r'Outcome: (.*?)\. Remedy:',x['messages'][-1]['content'])]
 assert len(labels)==len(o['ids'])
 pred[j]=labels
def key(t):return re.sub(r'\W','',t.lower())
held={key(f) for f in facts.values()}
def fit(name,X,Y,T):
 m=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2),LogisticRegression(C=3,max_iter=500,random_state=957))
 print(name,len(X),Counter(Y))
 for x,y in zip(v,m.fit(X,Y).predict(T),strict=True):x[name]=y
X=[];Y=[]
for x,m in zip(map(json.loads,open(b/'train.jsonl','rb')),map(json.loads,open(b/'train_meta.jsonl','rb')),strict=True):
 assert m['judgment_id'] not in meta
 t=x['messages'][1]['content'].split('PRECEDENTS')[0].split('CASE FACTS:')[1].strip()
 if label(m['verdict']) and key(t) not in held and 'APPLICABLE LAW' not in t:X.append(t);Y.append(label(m['verdict']))
fit('legacy',X,Y,[facts[x['id']] for x in v])
X=[];Y=[]
for x,m in zip(map(json.loads,open(b/'structured_v5_2/simulation_train.jsonl','rb')),map(json.loads,open(b/'structured_v5_2/source_audit.jsonl','rb')),strict=True):
 assert m['judgment_id'] not in meta
 u=json.loads(x['messages'][1]['content'])
 if key(u['facts']) in held:continue
 for a1,d1 in zip(u['requests'],json.loads(x['messages'][2]['content'])['decisions'],strict=True):
  if label(d1['formal_verdict']):
   X.append(u['facts']+' '+a1['current_request']);Y.append(label(d1['formal_verdict']))
fit('structured',X,Y,[facts[x['id']]+' '+x['request'] for x in v])
for x,n in zip(v,norm):
 ll=pred[x['id']];c=Counter(filter(bool,ll))
 x['precedents']=ll;x['vote']=c.most_common(1)[0][0] if c else ''
 x['support']=ll.count(x['formal']);x['norm']=n['normalized']
save('models',v)
sc=[x for x in v if x['formal_hit']]
for k in ['pred_formal','vote','legacy','structured']:
 print(k,sum(x[k]==x['formal'] for x in sc),sum(x[k]=='dismissed' and x['formal']!='dismissed' for x in sc),Counter(x[k] for x in sc))
print(Counter(x['support'] for x in sc),sum('remanded' in x['precedents'] for x in sc if x['norm']=='remanded'))
