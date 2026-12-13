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
old=base/'structured_v4_civil'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Civil.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if e.get('new_line') or ('audit215' in name and e['line']) or name.endswith(('civil_audit.jsonl','conditional_audit.jsonl','balance_audit.jsonl','relief_audit.jsonl')) or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
pool=[k for k,x in L.items() if k not in prior and x['facts'] and x['facts'] not in seen]
def get(i):return L[pool[i]]

sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert (len(tr),len(va),len(te))==(2901,273,284) and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
audit=[]
enc=lambda x:json.dumps(x,ensure_ascii=False)
def start(i):
 global k,x,t,a,b,w,req,dec,offsets,f
 k=pool[i];x=get(i);t=D[k];a,b=x['order_offsets'];f=x['facts'];offsets=x['facts_offsets']
 assert k in tr and k not in prior and x['source_sha256']==sha(t.encode()) and t[a:b].strip()==x['court_order'],i
 w=(x['reason_candidate'] or {}).get('quote')
 req=[];dec=[]
def span(l,r):
 h=t.rindex(l,0,a);return t[h:t.index(r,h)+len(r)]
def pair(p,n,q,label,r,affected=None,reason=None):
 d=dict(id=len(req)+1,requester=n,affected=affected or n)
 req.append(dict(**d,proceeding=p,current_request=q))
 dec.append(dict(**d,reasoning=reason or w,verdict=label,remedy=r))
def finish(kind):
 assert f=='\n'.join(t[l:r].strip() for l,r in offsets) and f not in seen and len(f)>350 and x['court_order'] not in f,k
 assert len(w)<1800 and w in t[:a] and w not in f,k
 seen.add(f);prior.add(k)
 cite={'IHC-2020-12963':'2008 SCMR 713','IHC-2023-120178':'1995 PLC 451','IHC-2024-159310':'2020 CLC 1064','LHC-2024-6335':'2022 MLD 1995','LHC-2026-7629':'2019 SCMR 1726','SCP-2016-0755':'2013 SCMR 1602'}.get(k)
 cites=[cite] if cite else []
 assert all(c in t for c in cites)
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=req[0]['current_request']) for c in cites])
 y=dict(decisions=dec,authorities_in_judgment=cites)
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(row_index=len(rows)-1,judgment_id=k,kind=kind,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=offsets,order_offsets=[a,b],order=x['court_order'],reason_anchor=w,citations=cites,pool_index=pool.index(k),context=t[max(0,a-550):a]))
A='Allowed';Deny='Dismissed'



assert len(prior)==454
A='Allowed';B='Partly allowed'
def case(key,anchor,opening):
 global a,b,w
 start(pool.index(key))
 global offsets,f
 a=t.rindex(opening);b=len(t)
 if key in ('LHC-2026-1989','LHC-2026-7629'):
  end=t.index('; raid was conducted' if key.endswith('1989') else ' It is argued that',offsets[-1][1])
  offsets=offsets[:-1]+[[offsets[-1][0],end]]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
 assert max(r for l,r in offsets)<=a
 x['court_order']=t[a:]
 h=t.rindex(anchor,0,a)
 w=t[h:a].strip()

def single(n,q,r,label=A,p='Petition'):
 pair(p,n,q,label,r)
 finish('partial remand' if label==B else 'remand')
case('IHC-2020-12963','secondary evidence cannot be admitted of the contents','In view of what has been discussed above, this revision')
w=w.split('Article.')[0]+'Article.'
single('Federal Board of Intermediate & Secondary Education, Islamabad','Challenge date of birth decrees','Set aside decisions of 14.01.2016 and 11.05.2016. Civil Judge Islamabad-West to rehear and rewrite judgment excluding documents whose originals respondent did not tender. Both sides may produce documents. Appear 12.08.2020.',A,'Civil Revision 326/2016')
case('IHC-2021-27914','It was obligatory on the D.G.T.O.','Therefore, instant petition allowed')
single('Rana Muhammad Shafqat','Challenge rejection of objections to respondent No.3’s election eligibility','Set aside order of 10.09.2020. DGTO to hear contesting parties and decide eligibility objections for BCCI Executive Committee, expected within one month of receipt. No costs.',A,'WP 2539/2020')
case('IHC-2022-82262','The injunctive order issued by the learned Trial Court','For the reasons aforementioned, I have no other option')
w=w.split('parties to the suit.')[0]+'parties to the suit.'
single('Khalique Zaman Chaudhary and others','Challenge refusal of impleadment as defendants','Set aside order of 18.10.2021. Trial Court to decide Order I Rule 10 application afresh without prejudice to main suit. No costs.')
case('IHC-2023-120178','Since the Inquiry Committee found','In view of the above, the instant petition is allowed')
single('Iffat Nawaz','Challenge removal from service and adverse NIRC orders','Set aside orders of 01.02.2021 and 09.02.2022. Return to Chairman NIRC for fresh decision. No costs.',A,'WP 1620/2022')
case('IHC-2024-159310','the learned executing Court made no effort','In view of the above, the instant appeal is allowed')
single('MCB Bank Limited','Challenge execution and possession charges ruling','Set aside order of 21.06.2023. Banking Court Islamabad to decide whether charges qualify as costs of executing decree of 18.02.2009 and whether actually incurred.',A,'Banking appeal')
case('IHC-2024-168126','Consequently, the impugned order dated 27.09.2023','In view of the above, instant petition is allowed')
single('Khayam Riazal','Challenge Justice of Peace order on complaint','Set aside 27.09.2023 order. Treat sections 22-A and 22-B petition as pending before Sessions Judge Islamabad East, expected to decide personally. Continue inquiry under letter of 08.04.2024 and submit report to Registrar within one month.')
case('LHC-2022-1777','There is no cavil that attached decree','Civil Revision No.1138/2013 is meritless')
w=w.split('essential acts were missing.')[0]+'essential acts were missing.'
pair('CR 1415/2013','Rao Talib Ali Khan','Challenge auction and confirmation of attached decree',B,'Set aside orders of 27.09.2011 and 26.01.2013 only as to sale and confirmation. Executing court to notify parties, ascertain FSV, use it as reserve and auction under CPC. Petitioner may satisfy money decree. No costs.')
pair('CR 1138/2013','Rao Muhammad Rafiq','Challenge auction as judgment debtor','Dismissed','Dismiss on merits. Attachment remains valid.',reason=span('Even the petitioner in C.R.No.1138/2013','attained finality.'))
finish('mixed')
case('LHC-2024-6335','I am of considered opinion that this was a fit case','In view of the above discussion, both the petitions')
for num,n in [('819','Mansoor Ali'),('905','Mst. Anam Hussain and minor')]:
 pair('WP '+num+'/2020',n,'Review appellate findings on maintenance and matrimonial property',B,'Set aside minor maintenance and alternate dowry valuation findings. Appellate Court to redetermine expeditiously, preferably within two months of certified copy receipt. Maintain findings on wife’s maintenance and gold ornaments.','Former spouses and minor')
finish('partial remand')
case('LHC-2026-1989','it was against the express provisions','In view of what has been discussed above, impugned order')
single('State through Prosecutor General, Punjab','Challenge magistrate ruling on physical remand application','Set aside 09.08.2019 order. Magistrate Section-30 Lahore to decide pending DACE physical remand application according to law. Parties to appear 02.04.2026.',A,'WP 61369/2019')
case('LHC-2026-2852','the impugned order dated 28.09.2022 has been passed','Consequently, this writ petition is allowed')
single('MCB Bank Ltd.','Challenge rejection of e-stamp claim under special hardship rule','Set aside 28.09.2022 order. Member Taxes, Board of Revenue Punjab to hear parties and promptly issue reasoned decision under Rule 11(21)(a), applying 12.04.2022 directions and considering Mst. Sakina Bibi.',A,'WP 78470/2022')
case('LHC-2026-3240','In any case the court could not dismiss','Resultantly this constitutional petition')
single('Muhammad Aslam','Challenge disposal of suit and request to withdraw with permission to file afresh','Set aside Shakargarh orders of 06.05.2022 and 16.01.2023. Restore suit and Order XXIII Rule 1 application to Trial Court for hearing and decision on merits.')
case('LHC-2026-7629','Keeping in view the above provision of law','In view of above, we are inclined')
single('Adamjee Insurance Company Limited','Challenge Tribunal judgment','Set aside judgment. Tribunal to decide afresh addressing material issues and giving reasons.',A,'Insurance appeal')
case('SCP-2019-0830','It shall, therefore, be fair','This appeal is, therefore, allowed')
pair('Bail appeal','Anti-Narcotics Force','Challenge grant of bail',A,'Set aside 16.05.2019 order. High Court to reconsider bail on merits. Respondent remains on ad-interim post-arrest bail pending fresh decision.','Respondent accused')
finish('remand')

def extract(key,sections,reason,opening):
 global f,offsets
 text=D[key];parts=[]
 for left,right in sections:
  h=text.index(left);parts.append([h,text.index(right,h)])
 L[key]['facts_offsets']=parts
 L[key]['facts']='\n'.join(text[l:r].strip() for l,r in parts)
 if key not in pool:pool.append(key)
 case(key,reason,opening)
extract('SCP-2017-1364',[('The facts of this appeal','-: 2 :- Heard')],'However, we find that this has absolutely','In the light of the above, this appeal is partly allowed')
for period,label,relief in [('before','Dismissed','No regulatory duty for declarations delivered before 13.03.2010.'),('on or after','Allowed','Apply notification to declarations filed on or after 13.03.2010 and goods still undeclared at the cutoff. Limit to the notification’s applicability.')]:
 pair('CA 1079/2011','Collector of Customs (Export) and others','Seek regulatory duty for goods with declaration '+period+' 13.03.2010'+(' or outstanding' if label==A else ''),label,relief,'Saifuddin')
finish('mixed')
extract('SCP-2020-1232',[('Hafeez Ullah (PW-3)','with massive marks'),('Prosecution produced as many','Learned counsel for')],'Investigative conclusions are consistent','We discovered from the record')
pair('Criminal Shariat Appeal 23/2017','Qaisar Mehmood','Challenge convictions and sentences',B,'Reduce both death penalties to life imprisonment running concurrently with credit for pre-trial detention.',reason='The evidence established culpability but the record showed he was a minor at the time of the offence.')
pair('Criminal Shariat Appeal 23/2017','Muhammad Shaban','Challenge convictions and sentences','Dismissed','Maintain convictions and sentences.')
finish('mixed')
extract('SCP-2023-1297',[('Petitioners along with two coaccused','The witnesses Abbad Ali')],'A bare perusal of the record reveals that something','Consequently, we convict the petitioners')
for person in ['Muhammad Abbas','Muhammad Ramzan']:
 pair('Jail Petition 355/2018',person,'Challenge conviction and life sentence',B,'Convert petition to appeal. Substitute section 302(c) PPC and fourteen years rigorous imprisonment. Preserve fine and default sentence.')
finish('partial')
extract('SCP-2017-1332',[('Petitioner along with seven','Muhammad Latif and Salam')],'However, as discussed above, we have observed','As a consequence, we convict the petitioner')
pair('Jail Petition 943/2017','Muhammad Ashraf @ Nikka','Challenge murder conviction and sentence',B,'Convert petition to appeal. Substitute section 302(c) PPC and time served. Release forthwith unless detained or required in another case.')
finish('partial')
extract('SCP-2016-0755',[('The appellant Amjad Shah','The police reached the hospital')],'Another ground for mitigation in sentence','For the foregoing reasons, this appeal is partly allowed')

w=w.split('19/20 years.')[0]+'19/20 years.'
pair('Criminal Appeal 103/2010','Amjad Shah','Challenge conviction and death sentence',B,'Replace death with life imprisonment under section 302(b) PPC. Keep Rs.200,000 fine and two years in default. Give section 382-B credit.')
finish('partial')
case('IHC-2020-26096','Crl. ReyNo.04 ol2020','Consequently; the instant criminal revision')
w=span('secondary evidence cannot be admitted','above-mentioned Article.')
single('Revision petitioner','Challenge cheque conviction and sentence','Set aside decisions of 30.07.2019 and 21.11.2019. Trial Magistrate to rehear and rewrite judgment excluding Ex.PA, Ex.PB and Ex.PH. Pending disposal release on Rs.2,00,000 bail bond with one surety and P.R. in like amount to satisfaction of Judicial Magistrate Section-30 Islamabad East.',B,'Criminal revision 04/2020')
out=base/'structured_v4_scoped'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
def counts(rs):
 return dict(collections.Counter(d['verdict'] for r in rs for d in json.loads(r['messages'][2]['content'])['decisions']))
assert rows[:454]==read(old/'simulation_train.jsonl')
assert len(seen)==len(rows)==454+len(audit)
assert len({e['judgment_id'] for e in audit})==len(audit)
def shingles(s):
 ts=re.findall('[a-z0-9]+',s.lower())
 return set(zip(*[ts[i:] for i in range(6)]))
grams=[shingles(json.loads(y['messages'][1]['content'])['facts']) for y in rows]
for e in audit:
 idx=e['row_index'];k=e['judgment_id'];t=D[k]
 assert k in tr and k not in va|te
 assert not any(len(z&grams[idx])>.5*min(len(z),len(grams[idx])) for z in grams[:idx])
 u,y=[json.loads(m['content']) for m in rows[idx]['messages'][1:]]
 assert len({q['id'] for q in u['requests']})==len(u['requests'])
 e['reason_offsets']=[]
 for q,d in zip(u['requests'],y['decisions'],strict=True):
  assert all(q[key]==d[key] for key in ('id','requester','affected'))
  assert d['remedy'] not in u['facts'] and d['reasoning'] not in u['facts']
  h=t.find(d['reasoning'])
  e['reason_offsets'].append(None if h<0 else [h,h+len(d['reasoning'])])
 assert y['authorities_in_judgment']==[c['citation'] for c in u['precedents']]
 assert (e['kind']=='mixed')==(len({d['verdict'] for d in y['decisions']})>1)
save('simulation_train.jsonl',rows)
save('scoped_audit.jsonl',audit)
report=dict(training_cases=len(rows),new_cases=len(audit),categories=dict(collections.Counter(e['kind'] for e in audit)),combined=counts(rows),added=counts(rows[454:]),empty_citations=sum(not e['citations'] for e in audit),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 scoped orders
Use simulation_train.jsonl alone. First 454 rows are the Civil edition. Keep all audits outside training. Rebuild with the Civil edition, ledger, cleaned corpus and split metadata.
Mixed means differing verdicts within a judgment. Remand is a remedy. Verdict follows the current proceeding. Partial remand includes a partial disposition returning only selected issues. The customs appeal is split by declaration date, not by person. Ancillary applications are outside scope. For the Shariat appeal the evidence of minority comes from the order. Some details necessary to reproduce relief may be unavailable before judgment.
Offsets are zero based end exclusive in cleaned full_text. Null reasoning offsets denote summaries. Exact evidence in audit may contain OCR errors.
Citation strings are selected mentions from the source opinions. The relevance field describes the issue. No independent reporter validation or external retrieval was performed. These inputs can reveal authorities unavailable at prediction time. Assess with independent retrieval. Counts describe dataset composition only.
Rebuild from repository root with scripts/judgesim_pilot/scoped_v4.py using the original ledger, local corpus and Civil edition.
""")
art=Path('judge-simulation/artifacts')
target=art/'JudgeSim-V4-Scoped.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Civil.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'scoped_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==rows
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
print(report)
