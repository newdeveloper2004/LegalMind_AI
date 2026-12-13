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
old=base/'structured_v4_scoped'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Scoped.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if e.get('new_line') or ('audit215' in name and e['line']) or name.endswith(('scoped_audit.jsonl','civil_audit.jsonl','conditional_audit.jsonl','balance_audit.jsonl','relief_audit.jsonl')) or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
pool=[k for k,x in L.items() if k not in prior and x['facts'] and x['facts'] not in seen]
def get(i):return L[pool[i]]

sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert (len(tr),len(va),len(te))==(2901,273,284) and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
audit=[]
enc=lambda x:json.dumps(x,ensure_ascii=False)

assert len(prior)==473
E=read(old/'scoped_audit.jsonl')

changes=[]
def enrich(e,refs):
 k=e['judgment_id'];t=D[k];idx=e['row_index']
 assert k in tr and k not in va|te and sha(t.encode())==e['sha256']
 msgs=rows[idx]['messages']
 u,y=[json.loads(m['content']) for m in msgs[1:]]
 assert not u['precedents'] and not y['authorities_in_judgment']
 for c,why in refs:
  h=t.index(c)
  u['precedents'].append(dict(citation=c,relevance=why))
  y['authorities_in_judgment'].append(c)
  changes.append(dict(judgment_id=k,row_index=idx,citation=c,relevance=why,offsets=[h,h+len(c)],context=t[max(0,h-220):h+350],sha256=e['sha256']))
 msgs[1]['content']=enc(u);msgs[2]['content']=enc(y)
for i,c,why in [
 (2,'1997 SCMR 171','Rashid Ahmad discusses whether lis pendens bars impleadment of a transferee.'),
 (5,'PLD 2016 SC 581','Younas Abbas addresses the role of the Justice of Peace in examining applications.'),
 (6,'AIR 1932 PAT 349','Domi Lal Sahu concerns Order XXI procedure for execution against an attached decree.'),
 (8,'1997 S.C.M.R. 304','Muhammad Sharif distinguishes phases of criminal proceedings including investigation.'),
 (9,'1991 MLD 1959','Sakina Bibi addresses consideration of special hardship in stamp refund claims.'),
 (10,'2013 SCMR 464','Muhammad Yar addresses the bar on a fresh suit under Order XXIII Rule 1.'),
 (12,'2015 SCMR 1077','Socha Gul distinguishes sentencing guidance from the inquiry at the bail stage.'),
 (13,'1986 SCMR 1917','Al-Samrez is invoked by the exporter. Its applicability after the statutory change is disputed.')]:
 enrich(E[i],[(c,why)])
A='Allowed';B='Partly allowed';X='Dismissed'
def begin(key,left,right,order):
 global k,t,a,f,offsets,req,dec
 k=key;t=D[k];a=t.rindex(order)
 assert k in tr-prior and k not in va|te
 l=t.index(left);r=t.index(right,l) if isinstance(right,str) else t.rindex('. ',l,right)+1
 assert l<r<a
 offsets=[[l,r]];f=t[l:r].strip();req=[];dec=[]
def pair(p,n,q,label,r,reason,affected=None):
 d=dict(id=len(req)+1,requester=n,affected=affected or n)
 req.append(dict(**d,proceeding=p,current_request=q))
 dec.append(dict(**d,reasoning=reason,verdict=label,remedy=r))
def done(*refs):
 assert f not in seen and len(f)>350
 seen.add(f);prior.add(k)
 u=dict(facts=f,requests=req,analogies=[],precedents=[])
 y=dict(decisions=dec,authorities_in_judgment=[])
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 e=dict(row_index=len(rows)-1,judgment_id=k,kind='mixed',source=next(d['source_url'] for d in cat if d['judgment_id']==k),sha256=sha(t.encode()),facts_offsets=offsets,order_offsets=[a,len(t)],order=t[a:],context=t[a-1800:a],citations=[c for c,w in refs])
 audit.append(e);enrich(e,refs)
begin('IHC-2025-223206','This judgment shall decide the captioned ICA','Since ICA No. 227','In view of the foregoing, the I.C.As')
why='The Assistant Director HR post was not a statutory public office vested with sovereign functions. No breach of a statutory instrument was identified.'
pair('ICA 227/2022','Rabeeya Pervez','Set aside adverse observations in the challenged paragraphs',A,'Set aside the challenged observations in paragraphs 12, 16, 17, 18, 21, 22, 23, 26, 27, 37, 45, 46, 61, 65 and 80.',why)
pair('ICA 228/2022','Usman Zafar','Reverse dismissal of quo warranto petition',X,'Maintain dismissal of WP 3426/2018.','The challenger failed to establish bona fides and the public office requirement was unmet.','Rabeeya Pervez')
pair('ICA 236/2022','Pakistan Telecommunication Authority','Contest paragraph 16 public office finding',A,'Set aside the paragraph 16 finding that the regular Director Coordination post held by the employee was a public office.',why,'Rabeeya Pervez')
done(('2023 SCMR 162','Jawad Ahmad Mir explains the scope of quo warranto for statutory or constitutional offices.'))
begin('IHC-2019-1454','Brief facts as referred by PW-5','On further search of the vehicle','Accordingly, captioned Crl. Appeal No.190/2016')
for n,why in [('Syed Karam Hussain Shah','Witnesses and exhibits supported recovery of three packets from the shoulder bag.'),('Zulfiqar Ali','Recovery witnesses corroborated the driver’s disclosure about two kilograms concealed in the doors.')]:
 pair('Criminal Appeal 190/2016',n,'Challenge conviction and sentence',X,'Maintain conviction and existing sentence.',why)
pair('Criminal Appeal 196/2016','Anti Narcotics Force','Seek enhancement and reversal of vehicle release',B,'Refuse enhancement. Set aside release of LRU-6885. ANF to take possession for confiscation to the State under section 32 CNSA and auction by DG ANF under the 2001 Rules.','The sentences had been served, but the vehicle concealed contraband in its cavities.','Both appellants and vehicle claimant')
done(*[(c,'Enhancement after completion of sentence and release.') for c in ['2002 SCMR 93','2006 SCMR 1091','2008 SCMR 817']])
begin('LHC-2025-5759','This single Judgment shall decide the titled','Learned counsel for the Petitioner submitted','In view of the above, the W. P. Nos. 3493')
pair('WP 3493/2022','Muhammad Umar Farooq','Contest marriage and family decree',X,'Reject challenge to marriage. No jactitation relief.','Witnesses, Nikahnama and marriage registration certificate supported marriage and consummation.','Benish Ghaffar')
pair('WP 3949/2025','Muhammad Aslam','Challenge minor maintenance decree',X,'Maintain Rs.5,000 monthly from institution until legal entitlement with 10% annual increase.','Birth during a valid marriage supported the presumption of legitimacy. Denial of marriage failed.','Muhammad Essa')
pair('WP 1829/2024','Benish Ghaffar','Seek maintenance, full dower and dowry relief',B,'Award Rs.15,000 monthly from institution with 10% annual increase until legal entitlement. Grant dower as prayed. Executing Court to assess current market value of house if required. Alternate dowry value Rs.200,000.','Proof of marriage and consummation removed the basis for restricting dower and denying maintenance. The Nikahnama established dower terms.','Muhammad Umar Farooq')
done(('2020 SCMR 959','Common legal questions and hearing the delayed connected petition on its merits.'))

def acquit(p,n,why,release='Release forthwith unless required in another case.'):
 pair('Criminal Appeal '+p,n,'Challenge conviction and sentence',A,'Set aside conviction and sentence. Acquit. '+release,why)
def ref(p,n):
 pair('Murder Reference '+p,'Trial court','Seek confirmation of death sentence',X,'Answer in the negative. Do not confirm death sentence.','Acquittal removes the basis for confirmation.',n)
def revision(p,n,target,what='sentence'):
 pair('Criminal Revision '+p,n,'Seek enhancement of '+what,X,'Dismiss revision without enhancement.','No conviction remains to support enhancement.',target)
doubt=('2024 SCMR 1507','A single reasonable doubt is sufficient for benefit of doubt.')
begin('LHC-2025-0773','Wasif Saeed (convict/appellant)',4600,'Consequently, Crl. Appeal No. 56099')
acquit('56099/2021','Wasif Saeed','The eyewitness account and corroboration were unreliable. Motive alone could not sustain conviction.')
ref('208/2021','Wasif Saeed')
pair('PSLA 56097/2021','Jannat-ul-Firdous','Challenge co-accused acquittals',X,'Dismiss leave request and preserve acquittals.','The same unreliable prosecution account did not justify interference.','Muhammad Rashid Saeed, Muhammad Saeed Awan, Mst. Jamila Saeed and Mst. Rabia Saeed')
done(doubt)
begin('LHC-2025-0864','Shahid alias Shahidi (convict/appellant)',4650,'Consequently, Crl. Appeal No. 848')
acquit('848/2022','Shahid alias Shahidi','Doubt about the presence of the eyewitnesses undermined the prosecution account.')
ref('234/2021','Shahid alias Shahidi')
pair('PSLA 846/2022','Saddam Hussain','Challenge acquittals',X,'Leave refused. Acquittals stand.','The doubtful witness account did not justify reversing acquittals.','Nazim Hussain and Ibrahim')
revision('847/2022','Saddam Hussain','Shahid alias Shahidi','compensation')
done(doubt)
begin('LHC-2025-4928','Zulfiqar Khan and Saqib Ali (appellants)','As shall be seen from the narration','Consequently, Crl. Appeal No. 702')
why='The prosecution did not establish the witnesses’ presence reliably and other accused were acquitted on the same evidence.'
acquit('702/2024','Zulfiqar Khan',why)
acquit('702/2024','Saqib Ali',why,'Already on bail. Discharge surety.')
revision('315/2024','Complainant in appeal 702/2024','Zulfiqar Khan and Saqib Ali','sentences')
done(doubt)
begin('LHC-2026-2030','Muhammad Nazir and Khushi Muhammad (appellants)',6660,'For the foregoing reasons, Criminal Appeal No.42209-J')
for n in ['Muhammad Nazir','Khushi Muhammad']:
 acquit('42209-J/2023',n,'The prosecution failed to discharge its burden. Among the doubts, no independent evidence established the alleged motive.')
revision('31321/2023','Abdul Razzaq','Muhammad Nazir and Khushi Muhammad','sentences')
done(('2009 SCMR 230','Reasonable doubt in the prosecution case.'))

begin('LHC-2023-4812','This single judgment will dispose of Crl. Appeal No.1503','Motive behind the occurrence as per complaint','In view of what has been discussed above, Criminal Appeal No.1503')
offsets=[[offsets[0][0],t.index('Primarily, Muhammad Waqar Adil')],[t.index('on 12.09.2020 Asif Ali'),offsets[0][1]]]
f='\n'.join(t[l:r].strip() for l,r in offsets)
why='The prosecution failed to prove the case. The recovered motorcycle could not reliably be linked to the occurrence and the alleged motive lacked supporting witnesses.'
acquit('1503/2023','Asif Ali',why)
acquit('1574/2023','Tauseef',why)
ref('42/2023','Asif Ali')
revision('3600/2023','Muhammad Waqar Adil','Tauseef','sentence and compensation')
done()
for edition,refs in [
 ('civil',[(384,'PLD 2021 Lahore 90','Noor-un-Nisa discusses timely access to justice in rent proceedings.'),
 (388,'2025 SCMR 60','Muhammad Mansab concerns service and setting aside an ex parte decree in a cheque recovery suit.'),
 (394,'2017 YLR 906','The petitioner invokes Azam Ali Khan in challenging the date of birth decree.'),
 (409,'PLD 2012 Supreme Court 371','Petitioners invoke Kamal Food on jurisdiction over fixed charges. The court distinguishes the argument.')]),
 ('conditional',[(324,'2022 SCMR 1','Shakeel Shah addresses statutory bail for delay in conclusion of trial.'),
 (332,'2017 P.Cr.LJ 479','Evidentiary weight of disclosure to police while in custody under Articles 38 and 39.'),
 (356,'1968 PCr.LJ 659','Application of section 145 CrPC to sealing a place of worship.')]),
 ('relief',[(295,'2016 CLD 1821','The appellant cites Umer Shariq to challenge refusal of leave to defend the banking suit.')])]:
 es={e['row_index']:e for e in read(base/('structured_v4_'+edition)/(edition+'_audit.jsonl'))}
 for i,c,why in refs:enrich(es[i],[(c,why)])
out=base/'structured_v4_mixed'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
def counts(rs):
 return dict(collections.Counter(d['verdict'] for r in rs for d in json.loads(r['messages'][2]['content'])['decisions']))
orig=read(old/'simulation_train.jsonl')
for idx,r in enumerate(orig):
 for j,field in [(1,'precedents'),(2,'authorities_in_judgment')]:
  a1,a2=[json.loads(x['messages'][j]['content']) for x in (r,rows[idx])]
  if a1!=a2:
   assert not a1[field] and a2[field]
   a1[field]=a2[field]
   assert a1==a2
def coverage(rs):return sum(bool(json.loads(r['messages'][1]['content'])['precedents']) for r in rs)
save('citation_changes.jsonl',changes)
assert len(seen)==len(rows)==473+len(audit)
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
save('mixed_audit.jsonl',audit)
report=dict(previous_coverage=coverage(orig),current_coverage=coverage(rows),training_cases=len(rows),new_cases=len(audit),categories=dict(collections.Counter(e['kind'] for e in audit)),combined=counts(rows),added=counts(rows[473:]),empty_citations=sum(not e['citations'] for e in audit),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 mixed orders
Train only on simulation_train.jsonl. First 473 rows retain Scoped content except citation enrichment documented in citation_changes.jsonl. Prior audits describe earlier versions. New mixed judgments include linked appeals and references. Negative confirmation references use Dismissed. Ancillary matters are outside scope. Names follow orders where spelling varies, with procedural role used for the complainant in revision 315/2024. Reasons are summaries. Verify details against cleaned text using judgment IDs.
Offsets are zero based end exclusive in cleaned full_text. Null reasoning offsets denote summaries. Exact evidence in audit may contain OCR errors.
Citation strings are selected mentions from the source opinions. The relevance field describes the issue. No independent reporter validation or external retrieval was performed. These inputs can reveal authorities unavailable at prediction time. Assess with independent retrieval. Counts describe dataset composition only.
Rebuild from repository root with scripts/judgesim_pilot/mixed_v4.py using the original ledger, local corpus and Scoped edition.
""")
art=Path('judge-simulation/artifacts')
target=art/'JudgeSim-V4-Mixed.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Scoped.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'mixed_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==rows
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
print(report)
