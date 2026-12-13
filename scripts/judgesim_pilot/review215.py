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
p=base/'structured_v4_review'
A=read(p/'pending.jsonl')
annotations="""7|Dr. Muhammad Naeem|self|Challenge supersession for BPS-21|Board assessment and foundation for low marks|Replace supersession with deferment. Establishment Division must ensure consideration at the next CSB meeting.
9|petitioner|respondents No.3 to 10|Permit comparison of disputed impressions|Expert comparison of disputed signatures|Set aside both lower orders and permit comparison of thumb impressions or signatures of respondents 3 to 10.
14|petitioner|petitioner and SNGPL|Reopen ex parte recovery proceedings|Compliance with prescribed service procedure|Vacate the ex parte proceedings and decree. Resume the Gas Utility Court suit with leave to defend to be sought within ten days of the first hearing. Both parties must appear. Four months is preferred for decision.|0
20|petitioner|self|Obtain a clean police character certificate after acquittal|Equal treatment of similarly placed applicants|Invalidate the FIR reference only. Respondent 4 must reissue within fifteen days of certified receipt and respondents must omit it in future. Internal records need not be erased. Notify the Inspector General to revise procedures.
21|Ali Muhammad Turab|self|Challenge placement on the Exit Control List|Mere criminal registration and restrictions on liberty|Set aside the Interior Ministry memorandum and remove the petitioner from the ECL.
35|petitioner|detainee|Quash preventive detention|Compliance with prescribed procedure for detention|Quash detention and release the detainee immediately unless required in another case.
43|revision petitioner|pre-emption plaintiffs|Overturn the appellate decree for possession|Direct knowledge of sale versus hearsay|Vacate the appellate decree and dismiss the pre-emption suit without costs.
46|Zahhid Rashid|self|Challenge supersession for promotion|Effect of pending disciplinary proceedings on promotion|Set aside the letter, treat supersession as deferment and submit promotion for consideration at the next CSB meeting. No costs.
53|M/s Abid CNG Station|self|Challenge OGRA decision of 24.01.2020|Statutory limits of review|Vacate the later decision and restore the 2018 decision. The existing penalty remains payable if unpaid. No costs.
55|petitioner|self|Challenge denial of family pension|Equality of dependent daughters|Invalidate the letter, transfer family pension within thirty days of receipt and pay the restored commuted portion with increases accrued since 2016 from the due date.
56|Petitioner|Petitioner and DHA|Obtain no demand certificates on remaining plots|Authority of DHA to mark caution|Vacate the order. DHA must remove the unlawful caution and issue NDCs for remaining exempted plots.|0
71|appellant|self|Challenge Fourth Schedule listing|Protection of fundamental rights against unjustified state action|Set aside notification, immediately remove the listing and inform the court.
77|petitioner|respondent No.3|Reverse restoration of election proceedings|Conclusion of trial after disposal of election petition|Set aside the order and dismiss respondent 3's restoration and delay condonation applications.
103|Oil and Gas Development Company Ltd.|Dr. Riaz Arshad|Overturn writ relief concerning absorption|Maintainability of service writ under non-statutory rules|Vacate the order and dismiss the employee's writ as not maintainable.
112|petitioner|self|Post-arrest bail in FIR 185/2022|Bail outside the prohibitory clause and its exceptions|Grant bail subject to bond and one matching surety satisfactory to the trial court. Respondents may seek recall for repeat offending.
115|Pervaiz Khan|self|Pre-arrest bail in FIR 299|Compliance with prescribed procedure|Dismiss for nonappearance and recall interim bail without resolving merits.
120|petitioner|self|Seek leave against dismissal of service appeal for limitation|Compliance with prescribed appeal procedure|Refuse leave. The time bar stands.|0
135|Rana Tahir Hassan Khan|self|Challenge withdrawal of exoneration and fresh inquiry|Repeated proceedings for the same misconduct|Set aside only the recall of exoneration and direction for a new inquiry. No costs.|0
138|Federal Board of Intermediate and Secondary Education|respondent|Challenge rectification of matriculation record|Weight of late birth registration|Set aside both decrees and dismiss the suit for declaration and correction of name and birth date. No costs.
139|Mahnoor Shahid|self|Post-arrest bail in FIR 205|Association and vicarious responsibility require trial|Grant conditional bail with one matching surety. Permit cash subject to trial court approval. Recall for misuse or attributable delay requires hearing both sides.
173|petitioner|petitioner and minor|Remove bond and travel restrictions|Liberty of parent and child under section 491|Set aside only the challenged bond, local surety and territorial restrictions.
178|Petitioner|self|Obtain reasoned determination of pension claim|Duty to give reasons|Vacate paragraph 6(c) only. Remit to Secretary, Ministry of Defence Division, Rawalpindi for a fresh reasoned decision after hearing all concerned within two months of certified receipt. Inform Deputy Registrar (Judicial).
209|petitioner|parties to investigation|Challenge change of investigation|Belated transfer of investigation|Set aside the change order. Send copies to DPO and trial court for further lawful proceedings."""

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus)==m['corpus_sha256'] and sha(p/'pending.jsonl')=='9cf0bc2eba7a2f3e11ff2963744ac90421c0284b463251eebab2c78af7261839'
for n,h in m['held_out_sha256'].items():assert sha(base/n)==h
tr,va,te=[{r['judgment_id'] for r in read(base/(n+'_meta.jsonl'))} for n in ('train','val','test')]
assert L.keys()<=tr and not(tr&va or tr&te or va&te) and (len(va),len(te))==(273,284)
rows=read(p/'simulation_train.jsonl')
prior={a['judgment_id'] for a in read(p/'review226.jsonl') if a['review']!='pending interpretation'}
prior.update(a['judgment_id'] for a in read(v/'audit.jsonl') if a['file']=='simulation_train')
assert len(prior)==len(rows)==18 and prior.isdisjoint(r['judgment_id'] for r in A)
ann={int(s.split('|')[0]):s.split('|')[1:] for s in annotations.splitlines()}
audit=[];pending=[]
def matches(pattern,s):return re.search(pattern,s,re.I)
for i,r in enumerate(A):
 k=r['judgment_id'];x=L[k];t=D[k];f=x['facts'];o=x['court_order'];a,b=x['order_offsets'];why=r['reason']['quote']
 assert hashlib.sha256(t.encode()).hexdigest()==x['source_sha256'] and o==t[a:b].strip() and why in t[:a]
 assert f=='\n'.join(t[u:w] for u,w in x['facts_offsets'])
 for c in r['citations']:
  u,w=c['offsets'];assert t[u:w]==c['citation'] and w<=a
 flags=r['flags'].copy()
 if matches('distinguish|not inclined to follow|not applicable|contrary view',why):flags.append('possible distinction or rejected authority')
 if matches('partly|partially|modified|to the extent|except|subject to',o):flags.append('qualified relief')
 if matches('both |these (appeals|petitions)|respectively|connected',o):flags.append('joint order')
 if matches('^No[.]|^we know|M/s[.]$|above discussion|foregoing reasons',why):flags.append('fragment or conclusory passage')
 if len(o)>900:flags.append('long or composite order')
 e=dict(judgment_id=k,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=x['facts_offsets'],order_offsets=[a,b],order=o,reason=why,reason_offsets=[t.index(why),t.index(why)+len(why)],flags=flags)
 if i in ann:
  who,affected,ask,topic,effect,*index=ann[i]
  affected=who if affected=='self' else affected
  c=r['citations'][int(index[0]) if index else -1]
  verdict='Dismissed' if i in [115,120] else 'Allowed'
  assert why not in f and o not in f and verdict in [q['verdict'] for q in r['clauses']],k
  assert who.lower() in f.lower() or who in ['revision petitioner','petitioner'],k
  role=dict(id=1,requester=who,affected=affected)
  user=dict(facts=f,requests=[dict(**role,current_request=ask)],precedents=[dict(citation=c['citation'],relevance=topic)],analogies=[])
  answer=dict(decisions=[dict(**role,reasoning=why,verdict=verdict,remedy=effect)],authorities_in_judgment=[c['citation']])
  rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=json.dumps(user,ensure_ascii=False)),dict(role='assistant',content=json.dumps(answer,ensure_ascii=False))]))
  e.update(line=len(rows),authority=c,decision=answer['decisions'][0])
 else:
  e.update(line=None,check=flags or ['confirm application of authority and coverage of relief'],authority_candidates=r['citations'],requests=r['request'])
  pending.append(e)
 audit.append(e)
assert len(set(e['judgment_id'] for e in audit))==215
out=base/'structured_v4_expanded'
out.mkdir(exist_ok=True)
for n,arr in [('simulation_train',rows),('pending',pending),('audit215',audit)]:
 (out/(n+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in arr),encoding='utf8')
print(len(rows),len(pending),collections.Counter(d['verdict'] for row in rows for d in json.loads(row['messages'][2]['content'])['decisions']))

(out/'README.md').write_text("""Structured V4 expanded research seed
Use simulation_train.jsonl only. No split files are included. Original lines 1-12 map to original_audit (file simulation_train), lines 13-18 to review226 (new_line), later lines to audit215 (line). Pending rows are screening records, not approved targets. Flags are heuristic, including flags retained on reviewed cases. The audit preserves raw order tails which can include signatures.
Evidence is from local cleaned judgment text, not independently checked against PDFs or cited reporters. Citation relevance and relief summaries are editorial, and a court-cited authority is selected retrospectively. Do not use this as a blind retrieval benchmark. Exact historical conditions and deadlines are in order text. The seed is skewed toward successful requests. Do not train on it alone.
Rebuild from repository root with python scripts/judgesim_pilot/review215.py using the existing review226 output and local sources.
""",encoding='utf8')
dest=Path('judge-simulation/artifacts/JudgeSim-V4-Expanded.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','simulation_train.jsonl','pending.jsonl','audit215.jsonl']:z.write(out/name,name)
 z.write(p/'review226.jsonl','review226.jsonl')
 z.write(v/'audit.jsonl','original_audit.jsonl')
 z.write(__file__,'review215.py')
with zipfile.ZipFile(dest) as z:assert not z.testzip() and len(z.read('simulation_train.jsonl').splitlines())==len(rows)
