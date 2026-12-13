import json, re, collections, gzip,hashlib,zipfile
from pathlib import Path
base=Path('output/finetune/judgesim')
v=base/'structured_v4'
def read(p):return list(map(json.loads,p.open('rb')))
L={x['judgment_id']:x for x in read(v/'source_ledger.jsonl')}
def complete(x):
 d=x['draft'];return bool(x['reason_candidate'] and all(d[a] for a in ('request_passages','formal_clauses','action_passages')) and (d['unassigned_authorities'] or d['analogies']))
K=[k for k,x in L.items() if complete(x)]
old=base/'structured_v4_review154'
cat=read(base/'structured_v3/training_catalog.jsonl')
corpus=Path('output/court_judgments/cleaned_judgments.jsonl.gz')
tr,va,te=[{r['judgment_id'] for r in read(base/(s+'_meta.jsonl'))} for s in ['train','val','test']]
D={d['judgment_id']:d['full_text'] for d in map(json.loads,gzip.open(corpus)) if d['judgment_id'] in tr}
def has(p,t):return re.search(p,t,re.I)
pool=[k for k,x in L.items() if k not in K and x['status']!='reviewed' and has('dismiss|refus|declin',x['court_order'])]
M=[i for i,k in enumerate(pool) if has('allowed|accepted|acquitted|modified|reduced',L[k]['court_order']) and has('revision|enhancement|enhanc|connected|whereas|partly',L[k]['court_order'])]
S=[]
for i,k in enumerate(pool):
 x=L[k];f=x['facts'];o=x['court_order'];q=x['reason_candidate'];c=x['draft']['unassigned_authorities']
 if f and q and c and has(r'\b(?:petition|appeal|revision|application)\b.{0,48}dismissed',o) and not has('allowed|accepted|modified|set.aside|acquitted|withdraw|petitions|appeals|infructuous',o) and not has('petitioners|appellants|applicants|connected',f[:350]):S.append(i)

old=base/'structured_v4_balanced'
annotations="""75|Waseem Khan alias Bhola|Seek post-arrest bail in FIR 527 dated 03.09.2021|Refuse bail at this stage without prejudice to trial
541|Usama Najam|Seek post-arrest bail in FIR 515 dated 03.06.2024|Refuse bail without prejudging merits. Trial court to conclude trial within one month and inform this court
262|Salah Uddin Khan|Challenge SNGPL prequalification terms dated 19.05.2020|Dismiss as not maintainable without costs or decision on merits. Filing branch to reject petitions naming official designations without legal personality as respondents
9|Better Engineered Solutions (Pvt.) Ltd.|Challenge order setting aside arbitral award|Maintain annulment of Mr. Mangrio's award on different grounds without costs
20|M/s Jubilee Life Insurance Company Limited|Challenge insurance order dated 08.12.2023|Maintain respondent No.1's order
44|Abid Hussain|Review dismissal of Civil Petition 923/2020|Leave order dated 21.10.2020 intact
63|Muhammad Iqbal|Reverse order of 07.06.2018 declining to reopen ex parte proceedings|Maintain order without costs
66|Asjad Asad Wasi|Reverse dismissal of WP 1403/2015 concerning resignation|Maintain dismissal without costs. Competent forum remains free to decide independently and respondents may extend benefits under WP 2082/2006
98|Rana Zafarullah|Challenge order in ex parte civil proceedings|Decline interference in limine
111|Muhammad Hashim Babar|Seek leave concerning confiscation of house|Refuse leave. Confiscation stands
175|Muhammad Shahbaz Bhatti|Reverse bail cancellation of 02.07.2024|Maintain cancellation. Trial court to expedite trial. Complainant must appear to give evidence. Accused may petition afresh if complainant fails to appear
184|Azhar Ali|Challenge service dismissal dated 21.09.2022|Reject as not maintainable without costs. Preserve any available remedy before competent forum
224|Kamran Ahmad|Challenge GEPCO promotion order dated 28.11.2016|Decline writ relief. GEPCO to continue promotion process according to law
249|Mst. Areeja Sidiqua|Challenge decree dated 26.12.2014 in declaration suit|Maintain decree against appellant
264|Ali Hassan and others|Challenge appellate judgment of 01.12.2022 concerning impleadment|Leave appellate judgment intact
297|Awais Gohar|Challenge judgment of 19.09.2023 and underlying order|Reject in limine without costs
325|Hassan|Challenge conviction and sentence in appeal 752-J/2018|Recall suspension of 11.10.2023. Return appellant to jail for remaining sentence with section 382-B credit. Discharge sureties
356|Civil revision petitioner|Challenge refusal to summon Arshad Sharif’s 2019 tax record on 06.01.2025|Maintain trial order
359|Muhammad Iqbal Afzal|Reverse closure of evidence on 10.06.2026|Maintain closure. Family Judge to conclude issue day to day within 15 days of receipt and report through DG District Judiciary. Directorate and District and Sessions Judges to obtain reports on family suits older than six months and pursue early disposal
381|M/s Pakistan General Insurance Limited|Challenge SECP direction to encash performance bonds|Decline writ relief on merits and statutory bar
410|Bilal Hassan|Reverse termination dated 31.05.2017|Leave termination intact
428|University of Agriculture, Faisalabad and others|Challenge Provincial Ombudsman order of 25.01.2018|Leave order on complaint intact
431|Zahid Saleem|Challenge lower court decisions concerning dowry decree|Maintain both decisions
436|Gul Muhammad|Seek reimbursement for liver transplant in China|Decline reimbursement direction without costs
442|M/s Reko Diq Mining Company|Challenge NIRC full bench order of 02.07.2025|NIRC proceedings to continue. No costs
455|Muhammad Sharif Awan|Challenge constitution of FBR inquiry committee on 07.05.2019|Dismiss as not maintainable
460|Muhammad Ayub|Challenge dismissal of revision on 09.06.2015|Maintain concurrent decisions without costs
477|Muhammad Ayyub Alam Khan|Challenge Kot Addu orders concerning permission to sell minor's property|Decline interference in limine
513|Noor Ellahi|Reverse dismissal of insurance claim for Rs. 10,15,200|Maintain decree of 25.10.2022
514|Ehsan Elahi|Challenge cancellation of appointment and appellate order of 29.08.2017|Leave impugned orders intact
540|M/s Spirit Industries (Private Limited)|Challenge Anti-Dumping Appellate Tribunal judgment of 15.04.2019|Maintain dismissal of time-barred appeal without costs"""
mix={
96:('Muhammad Shahbaz alias Honey|15995/2020','Hamza Irshad','16254/2020'),
105:('Ijaz Hussain|38/2014;Riaz Hussain|38/2014;Rab Nawaz|38/2014;Aman Ullah|38/2014','Mst. Hameeda Bibi','80/2014'),
163:('Muhammad Afzal|64331-J/2019','Waseem Nazir','43121/2019'),
266:('Fayyaz Ahmad|102-J/2018','Zadan Bibi','38/2018'),
315:('Tanveer|7335/2022','Mian Khan','26176/2022'),
316:('Muhammad Arif|175/2021','Wali Muhammad','66/2020')}
sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert len(va)==273 and len(te)==284 and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior={e['pool_index'] for e in read(old/'balance_audit.jsonl')}
audit=[]
def enc(x):return json.dumps(x,ensure_ascii=False)
def add(i):
 k=pool[i];x=L[k];t=D[k];f=x['facts'];o=x['court_order'];a,b=x['order_offsets']
 assert k in tr and sha(t.encode())==x['source_sha256'] and o==t[a:b].strip(),i
 assert f=='\n'.join(t[l:r].strip() for l,r in x['facts_offsets']) and f not in seen and f and o not in f,i
 if i==163:
  l=x['facts_offsets'][0][0];r=t.index('at the spot.',l)+12
  f=t[l:r];x['facts_offsets']=[[l,r]]
 assert f not in seen and i not in prior
 seen.add(f)
 w=x['reason_candidate']['quote']
 if i==23:w=t[t.rindex('As regards the petitioner',0,a):a].strip()
 c=x['draft']['unassigned_authorities'][-1]['citation'] if i!=19 else '2021 SCMR 1212'
 assert c in t and w in t[:a] and w not in f,i
 if i==541:w='In the case at hand, the petitioner is nominated in 09 other cases of similar nature.'
 if i==75:w=w[w.index('As mentioned above'):]
 markers={9:('Again assuming that Mr. Babai','cannot be held to be valid.'),66:('Since the appellant did not withdraw','finds himself in.'),175:('It seems that the Petitioner/Accused','absconsion.'),105:('PW-6 and PW-7 were being disbelieved','was homicidal.'),163:('Even otherwise, when substantive piece','loses its efficacy.'),316:('In this way, the prosecution has failed to prove the factum','Agency, Lahore.'),266:('Any break in the said chain','report unreliable.')}
 if i in markers:
  start,end=markers[i];l=t.index(start);r=t.index(end,l)+len(end);assert r<=a
  w=t[l:r]
 assert w in t[:a] and w not in f
 req=[];dec=[]
 def pair(p,n,z,q,r,label='Dismissed',why=w):
  d=dict(id=len(req)+1,requester=n,affected=z)
  req.append(dict(**d,proceeding=p,current_request=q))
  dec.append(dict(**d,reasoning=why,verdict=label,remedy=r+'.'))
 if i in mix:
  aa,h,j=mix[i];names=[]
  for s in aa.split(';'):
   n,p=s.split('|');names.append(n)
   r='Acquit and release forthwith unless required in another case'
   if i==105 and n in ('Riaz Hussain','Rab Nawaz'):r='Acquit and discharge surety bonds'
   if i==315:r='Acquit the appellant'
   if i==266:r+='. Preserve trial court directions on case property'
   pair('Criminal Appeal '+p,n,n,'Challenge conviction and sentence',r,'Allowed')
  pair('Criminal Revision '+j,h,', '.join(names),'Enhance sentence and compensation' if i==316 else 'Enhance sentence',{315:'Dismiss revision as infructuous',316:'Refuse enhancement of sentence and compensation'}.get(i,'Refuse enhancement following acquittal'),why='Acquittal leaves no sentence to enhance.')
  topic='Assessment of prosecution evidence'
 elif i==173:
  topic='Reasonable doubt in abduction case'
  pair('Criminal Appeal 43770/2019','Zahid Hussain','Zahid Hussain','Challenge conviction and sentence','Set aside conviction and sentence, acquit and discharge surety','Allowed')
  pair('Criminal Appeal 53561/2019','Faqeer Hussain through Mst. Nasreen Bibi','Mafia Bibi, Razia Bibi, Asia Bibi, Kaneez Fatima, Talib Hussain, Nazir Ahmad alias Baba Neela and Adnan','Challenge acquittal of co-accused','Dismiss as infructuous. Acquittals stand',why='The findings of reasonable doubt in the connected appeal render the challenge to the co-accused’s acquittal infructuous.')
 elif i==383:
  topic='Medical college affiliation'
  n='University of Health Sciences, Lahore'
  pair('WP 29214/2011',n,n,'Challenge recognition notification of 13.08.2011','Set aside notification','Allowed',t[t.rindex('In view of the foregoing, the notification',0,a):a].strip())
  pair('WP 19848/2011','Superior College','Superior College','Challenge affiliation notice','Decline interference with notice')
 elif i==470:
  topic='Civil jurisdiction over allotment dispute'
  n='Bashir Ahmad through legal representatives'
  pair('CR 1884/2016','Rival claimants',n,'Challenge both decrees for want of civil jurisdiction','Set aside decrees of 04.11.2015 and 10.07.2013. Dismiss declaratory suit for want of jurisdiction without costs. Competent forum to determine competing claims and effect of orders dated 16.03.2006 and 12.12.2006','Allowed')
  pair('CR 1883/2016',n,n,'Restore decree for disputed land','Refuse restoration without deciding allotment rights. No costs',why='The civil court lacked jurisdiction to entertain the suit, so its decree cannot be restored.')
 else:
  n,q,r=singles[i];topic=q
  pair('Current proceeding',n,'Muhammad Umer Ayyub' if i==477 else n,q,r)
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=topic)])
 y=dict(decisions=dec,authorities_in_judgment=[c])
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(row_index=len(rows)-1,judgment_id=k,pool_index=i,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=x['facts_offsets'],order_offsets=[a,b],order=o,reason=w,citation=c,citation_offset=t.index(c)))
singles={int(i):(n,q,r) for i,n,q,r in (s.split('|') for s in annotations.splitlines())}
for i in [*singles,*mix,173,383,470]:add(i)
print(len(rows),collections.Counter(d['verdict'] for r in rows for d in json.loads(r['messages'][2]['content'])['decisions']))

out=base/'structured_v4_wider'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
assert len(seen)==len(rows)
for row in rows:
 u,y=[json.loads(z['content']) for z in row['messages'][1:]]
 assert [q['id'] for q in u['requests']]==[q['id'] for q in y['decisions']]
def counts(rr):return dict(collections.Counter(d['verdict'] for r in rr for d in json.loads(r['messages'][2]['content'])['decisions']))
save('simulation_train.jsonl',rows)
save('balance_audit.jsonl',audit)
report=dict(training_cases=len(rows),new_cases=len(audit),combined=counts(rows),added=counts(rows[-len(audit):]),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 expanded training set
Use simulation_train.jsonl alone. It includes the 210-row balanced version unchanged followed by the wider corpus additions. No oversampling. Audit row indices start at zero. Source offsets refer to the local cleaned full_text. The audit includes target evidence and must stay out of model inputs.
Verification covers the local judgment text. Citations are mentions from the same opinion, not independent reporter checks or leakage-free retrieval. Do not supply these oracle citations in evaluation. Role names and request summaries may also require extraction at inference time.
Six criminal judgments include enhancement revisions. One includes an appeal against acquittal. Two civil judgments resolve separate requests. No claim of exhaustive coverage or performance improvement.
Rebuild from the audit repository root with python scripts/judgesim_pilot/wider_v4.py using the original ledger and review154 artifacts.
""")
art=Path('judge-simulation/artifacts')
with zipfile.ZipFile(art/'JudgeSim-V4-Wider.zip','w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Balanced.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'wider_v4.py')
 for n in prev.namelist():
  if n.startswith('review154/') or n in ['balance_audit.jsonl','README.md','manifest.json']:z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(art/'JudgeSim-V4-Wider.zip') as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
print(report['added'])
