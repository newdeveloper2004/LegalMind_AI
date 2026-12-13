import json, re, collections, gzip,hashlib,zipfile
from pathlib import Path
base=Path('output/finetune/judgesim')
v=base/'structured_v4'
def read(p):return list(map(json.loads,p.open('rb')))
L={x['judgment_id']:x for x in read(v/'source_ledger.jsonl')}
def complete(x):
 d=x['draft'];return bool(x['reason_candidate'] and all(d[a] for a in ('request_passages','formal_clauses','action_passages')) and (d['unassigned_authorities'] or d['analogies']))
K=[k for k,x in L.items() if complete(x)]
corpus=Path('output/court_judgments/cleaned_judgments.jsonl.gz')
D={d['judgment_id']:d['full_text'] for d in map(json.loads,gzip.open(corpus)) if d['judgment_id'] in L}

def hashb(b):return hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert len(K)==226 and hashb(corpus.read_bytes())==m['corpus_sha256']
for n,h in m['held_out_sha256'].items():assert hashb((base/n).read_bytes())==h
for n,h in m['sha256'].items():assert hashb((v/n).read_bytes())==h
tr,va,te=[{r['judgment_id'] for r in read(base/(n+'_meta.jsonl'))} for n in ('train','val','test')]
assert len(va)==273 and len(te)==284 and not (tr&te or tr&va or va&te) and L.keys()<=tr
out=base/'structured_v4_review'
out.mkdir(exist_ok=True)
def save(n,a):
 (out/n).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in a),encoding='utf8')
audit=[];expanded=read(v/'simulation_train.jsonl')
old={a['judgment_id'] for a in read(v/'audit.jsonl') if a['file']=='simulation_train'}
def span(q):
 i=t.index(q);return dict(quote=q,start=i,end=i+len(q))
def passage(a,b):
 i=t.index(a);return t[i:t.index(b,i)+len(b)]
def add(names,authority,topic,reason):
 for who in names:
  decision(who,who,'post-arrest bail','Allowed',reason,'Grant post-arrest bail on bond and surety subject to trial court satisfaction.',o,authority,topic)
def decision(who,affected,request,label,why,effect,order,cite,topic):
 i=len(req)+1
 req.append(dict(id=i,requester=who,affected=affected,current_request=request))
 answers.append(dict(id=i,requester=who,affected=affected,reasoning=why,verdict=label,remedy=effect))
 evidence.append(dict(id=i,requester=span(who),affected=span(affected),reasoning=span(why),authority=span(cite),order=span(order)))
 assert why not in f and order not in f
 prec[cite]=topic
for k in K:
 x=L[k];t=D[k];d=x['draft'];f=x['facts'];o=x['court_order'];a,b=x['order_offsets']
 assert hashb(t.encode())==x['source_sha256'] and t[a:b].strip()==o
 assert all(s in t[:a] for s in d['request_passages'])
 assert all(s['quote'] in o for s in d['formal_clauses']) and all(s['text'] in o for s in d['action_passages'])
 why=x['reason_candidate']['quote'];assert why in t[:a]
 flags=[];refs=[]
 for c in d['unassigned_authorities']:
  i,j=c['offsets'];assert t[i:j]==c['citation'] and j<=a
  refs.append(dict(**c,check='possible adverse treatment' if re.search('distinguish|not applicable|not inclined|inapplicable',c['context'],re.I) else 'mention only'))
 for h in d['analogies']:
  assert h['source'] in tr and h['passage'] in D[h['source']]
 if not refs:flags.append('retrieval only')
 if len(d['formal_clauses'])!=1 or re.search(r'\b(petitioners|appellants|applicants|petitions|appeals|respectively|whereas)\b',f+o,re.I):flags.append('check separate scopes')
 if why in f or re.search('precedent|held that|settled|^No[.]|tentative assessment',why,re.I):flags.append('check reasoning specificity')
 if re.search('judge|approved|reporting',o,re.I):flags.append('check signature boundary')
 if re.search('pre.arrest',f[:300],re.I) and re.search('post.arrest',o,re.I):flags.append('bail stage conflict')
 req=[];answers=[];prec={};evidence=[]
 if k in ['IHC-2021-34763','IHC-2021-33896']:
  names=['Muhammad Ali Junejo','Muhammad Hanif Khan'] if k.endswith('763') else ['Masood Jillani','Fakharuddin']
  add(names,'1996 SCMR 1132','Documentary evidence already held by prosecution and need for continued custody.',passage('The case depends upon the documentary evidence','I.O.'))
 if k=='IHC-2021-29688':
  add(['Reginald Chude Bjekwe'],'2009 SCMR 734','Pretrial detention in an emigration prosecution.',passage('When confronted, the Investigating Officer stated','by the present petitioner.'))
 if k=='IHC-2021-39847':
  add(['Waleed Arfaqat'],'2016 SCMR 18','Tentative judicial assessment before curtailing liberty.',passage('There is no allegation against the present petitioner','deceased of the case.'))
 if k=='SCP-2022-0823':
  decision('Abdul Ghafoor','Abdul Ghafoor','Challenge conviction on criminal appeal','Allowed',passage('Keeping in view the fact that the FIR was registered','given to the appellant.'),'Set aside the judgment, acquit and release immediately unless otherwise required.',passage('For what has been discussed above, this appeal is allowed','any other case.'),'1995 SCMR 127','Effect of unexplained FIR delay on reliability.')
 if k=='SCP-2017-0528':
  decision('Olas Khan','Olas Khan','CPLA 1885/2017 challenge refusal of bail','Dismissed',passage('The report does not exonerate','either side.'),'Bail remains refused. Early trial completion preferred.',passage('In view of the foregoing, we are not persuaded','period of four months.'),'PLD 2005 Supreme Court 364','Review of bail refusal in accountability proceedings.')
  decision('Chairman NAB','Saibzada Alamgir','CPLA 2259/2017 cancel existing bail','Dismissed',passage('Learned Special Prosecutor, NAB was not able','High Court.'),'Decline leave. Existing bail continues.','Accordingly, the Civil Petition No.2259 of 2017 is dismissed and leave declined.','2005 SCMR 1291','Cancellation and initial grant of bail have distinct tests.')
 if req:
  assert k not in old
  def msg(role,value):return dict(role=role,content=json.dumps(value,ensure_ascii=False))
  expanded.append(dict(messages=[expanded[0]['messages'][0],msg('user',dict(facts=f,requests=req,precedents=[dict(citation=c,relevance=p) for c,p in prec.items()],analogies=[])),msg('assistant',dict(decisions=answers,authorities_in_judgment=list(prec)))]))
 audit.append(dict(judgment_id=k,source_url=x['source_url'],sha256=x['source_sha256'],prior=x['status'],flags=flags,request=d['request_passages'],reason=span(why),citations=refs,analogies=d['analogies'],order=span(o),clauses=d['formal_clauses'],actions=d['action_passages'],review='added' if req else 'prior seed' if k in old else 'pending interpretation',new_evidence=evidence,new_line=len(expanded) if req else None))
save('review226.jsonl',audit);save('simulation_train.jsonl',expanded)
save('pending.jsonl',[r for r in audit if r['review']=='pending interpretation'])
print(len(expanded),collections.Counter(r['review'] for r in audit),collections.Counter(f for r in audit for f in r['flags']))

(out/'README.md').write_text("""Structured V4 incremental review
Run scripts/judgesim_pilot/review226.py from the repository root with local V4 and cleaned judgments. Original V4 remains separate.
The first 12 rows are the original seed. See original_audit.jsonl for their evidence, filtering file=simulation_train. New rows are indexed by new_line in review226.jsonl. Positions are Python character offsets in cleaned full_text. Only new_evidence contains newly reviewed party links. Other fields preserve raw extraction candidates including errors.
Citations checked in the deciding judgment only. No independent reporter verification. Analogy passages are not necessarily cited. Party role and legal effect are editorial annotations. Dismissed includes refusal of relief. Olas Khan's bail was declined, the preferred trial timeline was not a mandatory deadline. See new_evidence for exact conditions and qualifications. Keep the two related FIR 03/2021 examples grouped in any future resampling.
pending.jsonl is for manual review only. Empty flags do not establish correctness. The simulation file is a small research seed and should not be used as a complete training set.
""",encoding='utf8')
dest=Path('judge-simulation/artifacts/JudgeSim-V4-Review226.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','simulation_train.jsonl','review226.jsonl','pending.jsonl']:z.write(out/name,name)
 z.write(v/'audit.jsonl','original_audit.jsonl')
 z.write(v/'manifest.json','original_manifest.json')
 z.write(__file__,'review226.py')
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print(sum(len(json.loads(r['messages'][2]['content'])['decisions']) for r in expanded))
