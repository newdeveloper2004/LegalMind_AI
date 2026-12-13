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

annotations="""16|Mst. Farrukh Habib|Challenge declaration decree|Maintain decree of 23.5.2015
19|Maqbool Ali|Seek post-arrest bail in FIR 1573|Refuse bail
23|Haroon Wazir|Challenge NH&MP E&D Rules 2016|Dismiss in limine as not maintainable without deciding merits. Proper forum remains open
31|Romi Jutt|Quash FIR during investigation|Decline at threshold. Investigation may continue
38|Sajjad Ahmed|Challenge refusal of interim injunction|Maintain refusal of interim relief
40|Riaz Hussain|Challenge disciplinary notice|Decline intervention at notice stage in limine
41|Sarhad Engineering & Electric Company|Restrain bid security encashment|Maintain refusal without costs. Reserve merits
52|Syed Akif Hussain Shah|Correct date of birth|Leave concurrent findings intact without costs
60|Habib Bank Limited|Challenge NIRC reinstatement of respondent No.2|Maintain reinstatement. Back benefits depend on proof of no gainful employment between 14.04.2003 and 23.09.2019
62|Khushnood Ahmad|Challenge appellate rent order|Maintain Rent Controller's determination
67|Ndukwe Udoka Peter|Seek bail in narcotics FIR 30|Refuse bail without prejudicing trial
84|Iftikhar Hussain Shah Kazmi|Reverse disciplinary dismissal|Leave dismissal intact without costs
86|Qalab Hussain|Challenge Faysal Bank recovery decree|Uphold decree. Each party bears own costs
93|Raja Naseem Akhtar Abbasi|Challenge order of 16.07.2019 concerning ex parte decree|Leave order undisturbed without costs
97|M/s Kuwait Airways Company|Challenge reinstatement of Naila Asad|Maintain NIRC order
116|Iftikhar Ahmed and others|Seek armed forces service relief|Reject in limine for want of jurisdiction
119|Javed Akhtar|Challenge Dry Port transfer|Reject in limine. Transfer stands
123|Imrat Rafique|Challenge modified family decree|Maintain appellate findings
126|Sui Northern Gas Pipelines|Challenge OGRA complaint decision|Decline relief for laches and election of remedy
128|Muhammad Wali Khan|Challenge narcotics conviction|Maintain conviction and sentence
161|Muhammad Zafar|Seek constitutional service relief|Reject at threshold without deciding merits
171|Sultan Mehmood|Challenge service order of 15.12.2022|Decline jurisdiction under Article 212
190|Malik Javed Iqbal|Seek de-sealing of shop|Refuse intervention in limine
194|Ashfaq Ahmed|Challenge partial award of 08.11.2024|Dismiss as time barred without reaching merits
205|Muhammad Sarwar|Challenge acquittal of Mehboob Alam|Maintain acquittal
208|Muhammad Hanif|Reverse witness recall|Permit recall and defence cross-examination
214|Imtiaz Hussain|Challenge respondent No.2's actions|Decline discretionary intervention
219|Muhammad Tariq Bashir|Reverse closure of right to lead evidence|Maintain closure
234|Ch. Muhammad Arshad|Revise appellate order at Bhalwal|Maintain order without costs
237|Adnan Hamayun|Reverse acquittal in cheque case|Maintain acquittal
246|Mumtaz Hussain|Challenge succession certificate decision|Affirm judgments without costs
252|Ali Ejaz|Challenge Arbitration Council refusal of revocation|Maintain finding of non-maintainability without costs
265|Hafiz Muhammad Ashfaq|Contest non-promotion at SME Bank|Dismiss as non-maintainable without costs
306|Nosheen Ulfat|Correct CNIC date of birth|Deny correction. Pay Rs.25,000 in costs equally to respondents 1 and 2 within 15 days of issuance
310|M/s Reliance Insurance Company|Challenge marine insurance decree|Uphold decree without costs
322|Saeed Ahmed|Enforce conditional specific performance decree|Maintain appellate order given unmet deposit condition
323|Muhammad Iqbal Mehsood|Seek service relief against Pakistan Mineral Development Corporation|Dismiss as non-maintainable
330|Dr. Inamullah|Seek retrospective Directorate promotion|Decline writ relief in service matter without costs
347|Muhammad Shahzad|Remove blacklist entry and renew passport|Refuse discretionary relief
350|Muhammad Khursheed Khan|Challenge executing court order|Leave appellate judgment intact without costs
365|Federal Employees Cooperative Housing Society|Challenge FIA enquiry|Dismiss as premature
372|Muhammad Akram Nadeem|Challenge divorce certificate|Uphold council authority
378|Ghulam Hussain|Challenge interim injunction refusal|Dismiss in limine. Refusal stands
384|Tahir Taj Abbasi|Challenge concurrent findings on declaration|Leave findings intact without costs
386|Pakistan Oilfields Limited|Challenge non-extension of LPG contract|Decline writ relief without costs. Arbitration remains available
402|M/s R.A. Impex Importers & Exporters|Challenge PCSIR report|Dismiss with pending applications without costs
412|Pinggao-Akay-Transmark Joint Venture|Challenge procurement direction and review|Uphold both decisions
413|Wali Rehman|Challenge revenue orders|Decline intervention on maintainability and merits
432|Samsung Gulf Electronics FZE|Seek interim stay|Refuse stay
437|Muhammad Nawaz|Assert benami interest in one third of plot|Maintain concurrent decrees
479|Saghir Ahmad|Seek service relief|Reject non-statutory service claim without costs
495|Mst. Kubra Bibi|Challenge succession orders|Leave orders intact without costs
500|Shabbir Hussain|Challenge gift by declaratory proceedings|Reject in limine
520|Petitioner|Seek partial rejection of plaint concerning dowry articles|Maintain refusal
525|Zulfiqar Ali Parwaz|Transfer pre-arrest bail case|Refuse transfer. Trial court to proceed independently
544|Zaigham Imtiaz|Challenge interim consumer court order|Reject at threshold"""
mix={
132:('Ashfaq Hussain|684-J/2022;Abdul Majeed Shah|683-J/2022','Shafaqat Mehmood','340/2022'),
424:('Allah Ditta|1566-J/2019;Ijaz Ahmed|1567-J/2019','Bashir Ahmad','469/2019'),
434:('Jamroz Khan|47572/2023','Dil Muhammad','60819/2023'),
445:('Muhammad Shaban alias Shabani|116-J/2011','Bakht Ali','142/2011'),
491:('Usama Ali|77969-J/2019','Muhammad Aslam','62123/2019'),
543:('Muhammad Nadeem|151/2016','Mst. Bachal Mai','Enhancement')}
sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert len(va)==273 and len(te)==284 and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
audit=[]
def enc(x):return json.dumps(x,ensure_ascii=False)
def add(i):
 k=pool[i];x=L[k];t=D[k];f=x['facts'];o=x['court_order'];a,b=x['order_offsets']
 assert k in tr and sha(t.encode())==x['source_sha256'] and o==t[a:b].strip(),i
 assert f=='\n'.join(t[l:r].strip() for l,r in x['facts_offsets']) and f not in seen and f and o not in f,i
 seen.add(f)
 w=x['reason_candidate']['quote']
 if i==23:w=t[t.rindex('As regards the petitioner',0,a):a].strip()
 c=x['draft']['unassigned_authorities'][-1]['citation'] if i!=19 else '2021 SCMR 1212'
 assert c in t and w in t[:a] and w not in f,i
 starts={132:'We have noted that motive was only',434:'Therefore, prosecution could not clarify',491:'Even otherwise when there is no direct evidence',543:'In this way, the prosecution has miserably failed to prove the motive'}
 if i in starts:
  l=t.index(starts[i]);w=t[l:t.index('.',l)+1]+' '+w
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
   if i==445:r='Set aside Section 394 PPC conviction and sentence, acquit and discharge surety'
   if i in (434,491):r+='. Dispose of case property according to law and return trial record immediately'
   pair('Criminal Appeal '+p,n,n,'Challenge conviction and sentence',r,'Allowed')
  if i==132:pair('Murder Reference 51/2022','Referring trial court',names[0],'Confirm death sentence','Answer reference in the negative. Do not confirm death sentence','Dismissed')
  pair('Criminal Revision '+j,h,', '.join(names[-1:] if i==132 else names),'Convert life imprisonment to death' if i==132 else 'Enhance sentence','Refuse enhancement following acquittal',why='Acquittal leaves no sentence to enhance.')
  topic='Proof beyond reasonable doubt'
 elif i==72:
  n='Rawal Institute of Health Sciences';topic='Regulatory authority over medical colleges'
  pair('WP 1817/2016',n,n,'Challenge admissions closure and seek neutral inspection','Leave admissions restriction in force',why=t[t.rindex('P.M.&D.C.’s decision regarding',0,a):t.rindex('As regards the registration',0,a)].strip())
  pair('WP 3953/2018',n,n,'Challenge letter of 21.06.2018 and seek permission for 2018-19 admissions','Invalidate tuition deposit penalty only. Maintain intake restriction. Council to decide registration after compliance with Regulations 13 and 15. Results may be announced. On noncompliance Council may arrange student transfers under section 22','Partly allowed')
 else:
  n,q,r=singles[i];topic=q
  pair('Current proceeding',n,{60:'Respondent No.2',97:'Naila Asad',205:'Mehboob Alam',237:'Acquitted accused'}.get(i,n),q,r)
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=topic)])
 y=dict(decisions=dec,authorities_in_judgment=[c])
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(row_index=len(rows)-1,judgment_id=k,pool_index=i,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=x['facts_offsets'],order_offsets=[a,b],order=o,reason=w,citation=c,citation_offset=t.index(c)))
singles={int(i):(n,q,r) for i,n,q,r in (s.split('|') for s in annotations.splitlines())}
for i in [*singles,*mix,72]:add(i)
print(len(rows),collections.Counter(d['verdict'] for r in rows for d in json.loads(r['messages'][2]['content'])['decisions']))

out=base/'structured_v4_balanced'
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
Use simulation_train.jsonl alone. It includes review154 unchanged followed by the wider corpus additions. No oversampling. Audit row indices start at zero. Source offsets refer to the local cleaned full_text. The audit includes target evidence and must stay out of model inputs.
Verification covers the local judgment text. Citations are mentions from the same opinion, not independent reporter checks or leakage-free retrieval. Do not supply these oracle citations in evaluation. Role names and request summaries may also require extraction at inference time.
The six criminal mixed cases pair successful conviction challenges with unsuccessful enhancement requests. In pool 132 the request passage spells the complainant Shafaqat and the final clause Shafqat. Negative confirmation is encoded as refusal of confirmation. Pool 424 uses Ijaz Ahmed from the operative clause (caption Ahmad). Pool 72 separates two writ petitions. No claim of exhaustive review or improved validation performance.
Rebuild from the audit repository root with python scripts/judgesim_pilot/balance_v4.py using the original ledger and review154 artifacts.
""")
art=Path('judge-simulation/artifacts')
with zipfile.ZipFile(art/'JudgeSim-V4-Balanced.zip','w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Review154.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'balance_v4.py')
 for n in prev.namelist():
  if n.startswith('history/') or n in ['audit154.jsonl','README.md']:z.writestr('review154/'+n,prev.read(n))
with zipfile.ZipFile(art/'JudgeSim-V4-Balanced.zip') as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
print(report['added'])
