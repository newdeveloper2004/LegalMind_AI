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
old=base/'structured_v4_mixed'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Mixed.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if e.get('new_line') or ('audit215' in name and e['line']) or name.endswith(('mixed_audit.jsonl','scoped_audit.jsonl','civil_audit.jsonl','conditional_audit.jsonl','balance_audit.jsonl','relief_audit.jsonl')) or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
pool=[k for k,x in L.items() if k not in prior and x['facts'] and x['facts'] not in seen]
def get(i):return L[pool[i]]

sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert (len(tr),len(va),len(te))==(2901,273,284) and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
audit=[]
enc=lambda x:json.dumps(x,ensure_ascii=False)

assert len(prior)==481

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

def extra(left,right):
 global f
 l=t.index(left);r=t.index(right,l)
 assert r<=a
 offsets.append([l,r]);f+='\n'+t[l:r].strip()
begin('LHC-2024-5396','These are three regular first appeals','-:3:- Submissions','In view of the above, Appeals bearing')
pair('RFA 224/2018','Multan Development Authority','Reverse enhanced compensation for composite parcel',X,'Leave Rs.38,500 per Marla intact.','The Referee Court considered potential residential value alongside existing use.','Landowners in RFA 224')
for p in ['171/2016','132/2015']:
 pair('RFA '+p,'Landowners in RFA '+p,'Enhance compensation above Rs.10,000 per Marla',A,'Raise to Rs.38,500 per Marla plus 15% compulsory acquisition charges and 8% annual compound interest from possession to deposit or payment under section 28. Adjust sums already received.','Similarly situated owners under the same award were entitled to the benefit of the comparable valuation.','Multan Development Authority')
done(('2020 SCMR 265','Factors in valuing acquired land including potential use.'),('2014 SCMR 75','Begum Aziza on assessment of acquisition compensation.'))
begin('LHC-2024-5472','In the Banking recovery suits','The learned Single Judge in Chamber','In view of the question(s) answered')
extra('Accordingly, application of the judgment debtor','The said order is reproduced')
pair('EFA 248622/2018','Al-Makkah Press (Pvt.) Ltd. and others','Return execution for lack of pecuniary jurisdiction',X,'Affirm 16.10.2018 order refusing return on jurisdictional grounds.','A decree below the monetary threshold does not deprive the High Court of execution jurisdiction where the recovery suit was properly instituted.','Standard Chartered Bank (Pakistan) Limited and others')
pair('EFA 43805/2021','Appellant in MCB Bank v Al-Hameed Rice Mills','Reverse transfer of execution based on decree amount',A,'Set aside 08.06.2021 transfer order. High Court retains execution jurisdiction.','The original claim controlled. The contrary Faran Maiz decision was held per incuriam.')
done(('2019 CLD 219','Eden Developers addresses jurisdiction by amount claimed rather than amount decreed.'))
begin('LHC-2026-5749','This consolidated judgment shall decide',3680,'FINAL ORDER')
for p,n in [('RFA 504/2023','Province of Punjab through District Collector Multan and others'),('RSA 01/2024','Pak P.W.D. and others')]:
 pair(p,n,'Reverse ownership, revenue record and compensation findings',X,'Maintain ownership, invalidity of Fard Badar 634 to the extent of plaintiffs’ ownership, record correction and compensation subject to amounts received. No costs.','Acquisition records and public use supported the owners’ entitlement despite the disputed revenue entry.','Plaintiff landowners')
 pair(p,n,'Set aside special costs award',A,'Set aside one-time 20% costs. Trial Court to hear parties and redetermine quantum by reasoned order. No costs.','The trial court gave no sufficient basis for calculating the percentage.','Plaintiff landowners')
for num,n in [(478,'Farooq Ahmad'),(479,'Mushtaq Ali and others'),(484,'Muhammad Arjumand Khan and others')]:
 pair(f'RFA {num}/2023',n,'Replace one-time special costs with 20% annually on market value until payment','Partly allowed','Vacate one-time quantum and return quantum to Trial Court for hearing and reasoned decision. Decline requested annual rate. No costs.','Neither the annual enhancement nor the original one-time percentage had sufficient justification.')
done(('2011 YLR 1625','Judicial determination of disputed rights involving complex facts or law.'))
begin('IHC-2021-42371','Through this judgment, this Court will decide','The basic contention of the learned counsel','For the aforesaid reasons, Writ Petition No. 3663')
extra('Respondent No.3 joined the service of the petitioner on 01.12.1992','One of the objections raised')
for p,why in [('3661/2015','The 26.08.1994 appointment letter and press ID supported employment. The earlier determination concerning MIDAS was final.'),('3662/2015','The 05.08.1994 appointment letter supported employment and the MIDAS determination was final.'),('3663/2015','The employee left on 28.08.2008 and applied on 07.05.2012, outside the three years under Article 181.'),('153/2016','The appointment letter dated 18.07.1994 and ID card supported newspaper employment.'),('154/2016','Appointment in 2008, the letter and ID supported employee status despite termination.'),('156/2016','The appointment letter of 01.07.1996 and ID supported employee status.'),('173/2016','The periods of service including rejoining in 2011 supported the tribunal finding. No evidentiary error was shown.')]:
 win=p=='3663/2015'
 pair('WP '+p,'The Daily Al-Akhbar','Set aside ITNE wage award enforcement order'+(' on limitation grounds' if win else ''),A if win else X,'Set aside ITNE order of 30.06.2015 for this application only.' if win else 'Maintain ITNE order of '+('30.06.2015.' if p.endswith('2015') else '04.11.2015.'),why,'Respondent No.3 in WP '+p)
done(('2019 PLC(CS) 541','Daily Khabrain addresses newspaper employee status and Article 181 limitation on award enforcement.'))
begin('IHC-2018-15091','This judgment shall decide instant appeal','Learned counsels did concede','In view of referred position of law and facts')
pair('ICA 34/2017','Pakistan Telecommunication Company Limited','Reverse pension parity ruling',X,'Maintain judgment under appeal.','Statutory protection of transferred T&T staff extended to pension benefits.','Noor Wali Khan and others')
for num,n in [(2111,'Muhammad Amjad Aziz and others'),(2112,'Ghulam Distgir and others'),(2119,'Muhammad Azam and others'),(2206,'Amanulah and others'),(2258,'Syed Muhammad Husnain Zaidi and others'),(2265,'Muhammad Ashfaq Ajmal and others'),(2346,'Muhammad Imran Shafi'),(2801,'Muhammad Tariq and others'),(3743,'Muhammad Amjad Anwar')]:
 pair(f'WP {num}/'+('2016' if num==3743 else '2015'),n,'Obtain pension parity including increases',A,'Extend the same pension benefits and increases as for government servants.','Transfer from the former T&T Department preserved protected pension terms.')
done(('2015 SCMR 1783','Muhammad Riaz concerns pension rights of transferred telecommunications employees.'))

begin('IHC-2022-107864','Through this judgment this Court will decide','In judgment dated 23.05.2019','For the aforementioned reasons, all the Writ Petitions')
for num,n in [(375,'Naeema Akhtar'),(376,'Yasmeen Akhtar'),(377,'Naeema Akhtar'),(378,'Yasmeen Akhtar'),(449,'Asima Bibi and another'),(450,'Asima Bibi')]:
 pair(f'WP {num}/2021',n,'Reverse appellate decree concerning inherited houses',A,'Set aside appellate decree of 09.12.2020 and restore Civil Court judgment. Remand only rent shares for hearing based on possession periods and benefits. Appear 22.11.2022. No costs.','The nikahnamas did not establish title. Excluded heirs were entitled to their share of rental benefit but the dates and shares required determination.','Successors of Muhammad Asif Khan and Ameer Begum')
pair('WP 269/2021','Amina Shahid','Challenge only the rent award',X,'Dismiss petition. No share established for Amina Shahid in either house. No costs.','The claimed dower entry did not establish ownership of inherited property.')
done(('2017 SCMR 1934','Proof of authenticity of documents relied on for property claims.'),('2011 SCMR 1483','Proof of documents offered in support of the asserted interests.'))
begin('IHC-2017-0457','This judgment shall decide the instant writ petition','Mr. Munawar-us-Salam, Advocate Supreme Court','For the aforementioned reasons, all the titled writ petitions')
extra('Learned counsel for the petitioner Malik Kashif','The petitioners are aggrieved of the initial')
why='The government and distribution companies were stakeholders requiring a hearing. A preliminary leave requirement impaired the statutory review power.'
for num,n in [(2771,'LESCO'),(2727,'MEPCO'),(3037,'GEPCO'),(2854,'IESCO'),(3148,'FESCO'),(3063,'PESCO'),(3023,'SEPCO'),(3024,'HESCO')]:
 pair(f'WP {num}/2016',n,'Challenge tariff process, refusal of review and reconsideration decision',A,'Set aside redetermination order. NEPRA to hear Federal Government and DISCOs and decide within section 31(4) proviso period. Petitioners and Government to facilitate without adjournments.',why,'NEPRA and tariff stakeholders')
for num,n in [(3752,'Ejaz Textile Mills Limited'),(4013,'Acro Textile Mills Limited')]:
 pair(f'WP {num}/2016',n,'Seek notification of tariff as determined by NEPRA',X,'Decline to compel notification on the existing redetermination.',why)
done(('2016 SCMR 550','NEPRA review powers and the procedural barrier to review.'))
begin('IHC-2016-0281','In all the petitions (except Writ Petition','In the petitions vires','For the foregoing reasons, the instant petition as well as petitions')
extra('Mian Muhammad Zafar Iqbal, Advocate filed W.P.','Mr. Qasim Wadood')
schools='Educational Services (Pvt.) Limited and other school petitioners'
p='WP 3178/2015 and scheduled school petitions'
pair(p,schools,'Invalidate fee freeze and refund notification',A,'Declare notification of 23.09.2015 illegal and without lawful authority.','The blanket directive ignored individual costs, lacked procedural fairness and imposed retrospective refunds.','PEIRA')
pair(p,schools,'Invalidate statutory fee regulation powers',X,'Reject vires challenge. Retain statutory power to regulate fees.','Article 18 permits legal qualifications on trade. Regulation must consider institutional costs.')
pair('WP 3272/2015','Parent petitioner','Require oversight of annual school fee increases','Disposed with directions','Dispose with observations that PEIRA may fix fees and the Federation is expected to frame rules expeditiously.','Regulation requires an appropriate framework and attention to individual institutions.','Federation and PEIRA')
pair('WP 3715/2012','Ammar A. Sehri','Compel registration and action against excessive fees',X,'Dismiss mandamus petition for want of standing.','The petitioner did not establish status as an aggrieved person.')
done(('PLD 1964 SC 494','Limits on retrospective effect of notifications.'),('PLD 1961 Supreme Court 192','Standing and prior approach to authorities for mandamus.'))
audit[-1]['note']='Reasons discuss 5(1)(h) but the final order prints 5(1)(c). No inference about the disputed letter.'
begin('SCP-2015-0208','The brief facts of the case in relation to Civil Appeal','First of all we shall take up','For the foregoing, Civil Appeal No. 508')
pair('CA 508/2017','Sardar Sher Bahadar Khan and others','Challenge defection findings and composition of ECP bench',X,'Maintain ECP order dated 25.01.2016.','The appellants knew the party direction but voted against it. A smaller bench alone did not invalidate the order.')
pair('CA 681/2017','Asghar and others','Challenge defection findings',A,'Declare defection declaration of 16.09.2015 upheld on 03.11.2015 void.','Nomination papers did not prove a direction to vote or abstain. Neither a written direction nor affidavit substantiating oral communication was produced.')
pair('CP 1640/2017','Mst. Noor Jehan','Seek reversal of defection determination',X,'Leave the adverse defection ruling undisturbed.','Specific voting directions went unanswered in the show cause process and the petitioner admitted voting for a rival.')
done(('2012 SCMR 448','Cited in argument concerning the composition of the Election Commission.'))
begin('SCP-2013-0124','Admissions would be open to local','It is pertinent to note that the Government of the Punjab','For the foregoing reasons, the CA No.2234')
extra('The Secretary, Economics Affairs Division','It is important to note that following')
extra('The details of the proceedings of the High Court','It is to be noted that pending decision')
why='Facilities and educational costs differed by location. The High Court lacked a basis to require a uniform US$5,000 annual contribution.'
for p,n,target in [('CA 2234/2005','Secretary Economic Affairs Division and others','Anwarul Haq Ahmed'),('CP 1587-L/2010','Punjab Health Secretary','Noorien S. Bokharee and another'),('CP 1588-L/2010','Punjab Health Secretary','Hassan Ashraf')]:
 pair(p,n,'Challenge uniform endowment contribution ruling',A,'Remove mandatory uniform US$5,000 annual contribution. Apply accepted self-finance terms. No costs.',why,target)
for p,n,q in [('CA 2235/2005','Anwarul Haq Ahmed','Challenge even the reduced US$5,000 contribution'),('CA 61/2006','Zainab Iqbal Mian','Challenge self-finance scheme')]:
 pair(p,n,q,X,'Reject student challenge. No costs.','Students accepted self-finance admission terms and were estopped from repudiating the contribution.')
for num,n in [(445,'Sara Bukhtiar and others'),(454,'Khadija Akram Ch. and others')]:
 pair(f'CP {num}-L/2012','Principal/EO Fatima Jinnah Medical College for Women Lahore','Challenge related endowment ruling','Disposed as infructuous','Record time bar and infructuousness. No costs.','Petitions were late and relief in connected appeals made separate adjudication unnecessary.',n)
done(('AIR 1972 SC 1311','Promissory estoppel and acceptance of admission conditions.'))

begin('LHC-2026-1377','The appellant-bank filed suit','We have heard the arguments','The claim of mark-up by the appellant-bank')
def bank(q,label,r,why):
 pair('RFA 31/2024','Meezan Bank Limited',q,label,r,why,'Muhammad Kashif and others')
bank('Recover accrued markup and statutory cost of funds',A,'Remand to Banking Court to quantify markup through institution of suit. Award cost of funds after institution until realization.','The lower court used the last instalment instead of suit filing as the default date.')
bank('Recover contractual markup from suit filing to expiry',X,'Reject post-filing contractual markup.','By suing before expiry the bank surrendered contractual markup for the remaining term.')
bank('Recover charity, termination and other charges',X,'Reject these additional charges.','Only lawful contractual liabilities qualified and the court applied prior decisions excluding these charges.')
done(('2023 CLD 554','Rana Muhammad Ausaf on filing before the facility expires.'),('2024 CLD 852','Authority cited on inadmissible additional charges.'))
begin('IHC-2023-121886','What good is a guarantee cheque','The learned trial court decreed','Resultantly, this appeal is allowed in part')
pair('RFA 85/2015','Malik Manzoor Hussain','Defeat liability because cheque was a guarantee',X,'Maintain liability for proven debt.','No discharge of the obligation or agreement against presentment was proved.','Muhammad Khalid Zaman')
pair('RFA 85/2015','Malik Manzoor Hussain','Contest Rs.3,000,000 decree and bank rate markup',A,'Substitute Rs.1,500,000 principal plus Rs.600,000 interest. Draw amended decree.','Admitted consideration was half the cheque amount. Section 34 interest at 8% for five years excluded seven years of appellate delay.','Muhammad Khalid Zaman')
done()
begin('IHC-2016-0322','All eleven petitioners','CONTENTIONS LEARNED','Having taken this position, respondent No.1 is estopped')
pair('Housing writ','Ednan Syed and other Drive-I members','Protect priority over Drive-II in future schemes',A,'Restrict allotments in F-14, F-15 and future schemes to Drive-I members until accommodated or they refuse an offer in an existing scheme.','The Foundation represented that registration would extend to future schemes and Bharakahu could not accommodate everyone.','Federal Government Employees Housing Foundation')
pair('Housing writ','Ednan Syed and other Drive-I members','Retain priority after refusing an existing offer to await a preferred scheme',X,'Refusal forfeits the Drive-I offer right. Members may apply under Drive-II.','There was no representation guaranteeing a choice of scheme.')
done(('PLD 2008 SC 476','Azra Riffat Rana addresses promissory estoppel in executive action.'))
begin('IHC-2022-104551','The learned family court decreed','The learned counsel for the petitioner during arguments','Resultantly, this writ petition is allowed in part')
pair('WP 1358/2021','Nasir Mehmood','Recover full gold dower after khula',A,'Set aside half-retention provision. Wife to return all eight tolas of gold. No costs.','Section 10(4) required return of dower received. Reciprocal benefits did not allow half retention or make return a precondition to khula.','Former wife')
pair('WP 1358/2021','Nasir Mehmood','Challenge findings concerning dowry articles',X,'Leave remainder of decree intact. No costs.','Constitutional review was not a fresh appraisal of disputed evidence about the dowry list.','Former wife')
done(('2019 CLC 1562','Family court relied on reciprocal benefits. The reviewing court declined to follow that approach.'),('PLD 2006 Karachi 563','Lower court authority on dower retention held to overlook the statutory proviso.'))
for edition,idx,refs in [
 ('relief',278,[('2010 PLC (C.S.) 1003','Scope of the newspaper tribunal’s jurisdiction over implementation of wage awards.')]),
 ('civil',412,[('2016 PLC 367','Grievance notice and procedure under section 33 before approaching NIRC.')]),
 ('civil',447,[('PLD 1991 SC 963','Cited by counsel against a stamp penalty.'),('AIR 1966 Punjab 293','Authority invoked in argument on liability to stamp penalty.')]),
 ('mixed',480,[('PLD 2018 SC 813','Muhammad Abid on completeness of circumstantial evidence.')])]:
 e=next(e for e in read(base/('structured_v4_'+edition)/(edition+'_audit.jsonl')) if e['row_index']==idx)
 enrich(e,refs)

begin('LHC-2025-7187','This is a joint application/petition','However, the observations made by the Commission','The Petition is, therefore, allowed as prayed')
extra('Three unsecured creditors, namely','The objections raised are primarily')
pair('CO 78664/2024','Fatima Fertilizer Company Limited and Pakarab Fertilizers Limited','Sanction partial demerger in return for shares',A,'Sanction the scheme of arrangement as prayed.','Shareholders approved the scheme, regulatory compliance was confirmed and no conflict with law or public interest was shown.')
for n in ['Standard Chartered Bank United Kingdom','Standard Chartered Bank Pakistan','Agri Commodities & Finance FZ-LLC']:
 pair('Objections in CO 78664/2024',n,'Oppose the scheme and pursue connected applications',X,'Reject objection and dismiss connected applications for documents and information.','The spin-off did not restructure liabilities or impair the rights of unsecured creditors.')
done(('2022 CLD 630','Nina Industries addressed similar objections from unsecured creditors.'),('2015 CLD 2010','Review of statutory compliance and fairness of an arrangement.'),('2025 CLD 1211','Supervisory role in sanctioning an arrangement.'))
begin('LHC-2021-5449','Through this single judgment, I intend to decide the titled civil revision','Defendants No.1 to 10 filed','The judgments and decrees of both the learned lower courts are modified')
extra('Remained dis-satisfied, both plaintiffs','I have heard learned counsel')
p='CR 1266/2002';n='Noor Muhammad and other heirs of Sammand'
pair(p,n,'Challenge mutations 9, 37 and 327',X,'Maintain findings for all three mutations. Parties bear own costs.','No residue of Akbar’s estate was available to these plaintiffs and they lacked standing to contest Izzat Khatoon’s succession.')
pair(p,n,'Invalidate gift mutation 511',X,'Maintain dismissal concerning mutation 511. Parties bear own costs.','Plaintiffs did not put the challenged mutation into evidence.')
pair(p,n,'Correct succession under mutation 373','Partly allowed','Correct mutation 373 to widow 1/8, daughter 1/2 and paternal uncles’ sons collectively 3/8. Leave individual entitlements undetermined. Parties bear own costs.','The widow and daughter did not exhaust Qasim’s estate. Death certificates needed to identify individual residuaries were missing.')
pair('CR 614-D/2002','Mst. Sukhan through legal representatives and others','Dismiss the entire suit',X,'Decline total dismissal. Preserve relief only as to corrected mutation 373. Parties bear own costs.','The recorded 7/8 for the daughter excluded the 3/8 residue due to paternal cousins.')
done()
out=base/'structured_v4_civil_split'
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
assert len(seen)==len(rows)==481+len(audit)
assert len({e['judgment_id'] for e in audit})==len(audit)
def shingles(s):
 ts=re.findall('[a-z0-9]+',s.lower())
 return set(zip(*[ts[i:] for i in range(6)]))
grams=[shingles(json.loads(y['messages'][1]['content'])['facts']) for y in rows]
for e in audit:
 idx=e['row_index'];k=e['judgment_id'];t=D[k]
 assert k in tr and k not in va|te
 assert all(0<=l<r<=e['order_offsets'][0] for l,r in e['facts_offsets'])
 assert json.loads(rows[idx]['messages'][1]['content'])['facts']=='\n'.join(t[l:r].strip() for l,r in e['facts_offsets'])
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
save('civil_split_audit.jsonl',audit)
report=dict(previous_coverage=coverage(orig),current_coverage=coverage(rows),training_cases=len(rows),new_cases=len(audit),categories=dict(collections.Counter(e['kind'] for e in audit)),combined=counts(rows),added=counts(rows[481:]),empty_citations=sum(not e['citations'] for e in audit),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 mixed orders
Train only on simulation_train.jsonl. First 481 rows retain Mixed content except citation enrichment documented in citation_changes.jsonl. Prior audits describe earlier versions. Each new judgment has different results across connected proceedings or individual requests. Do not treat these decisions as independent judgments. Claim-level splits include the guarantee cheque, housing priority, dower, school fee, bank markup and land costs matters. Some request descriptions reconstruct the issues from the reasons. Earlier evidence may omit facts used by the court. In the rate review case the remedy follows the operative hearing direction. In WP 3178 see audit note on inconsistent subsection lettering. For the newspaper litigation WP 3662 follows the final order year. Mixed outcomes in long consolidated cases can require extra context. Check token limits before training.
In CR 614-D the dismissal label applies to the request for total dismissal. The order formally disposes of both revisions. For RFA 478, 479 and 484 partial allowance records the remand and denial of the requested annual rate.\nOffsets are zero based end exclusive in cleaned full_text. Null reasoning offsets denote summaries. Exact evidence in audit may contain OCR errors.
Citation strings are selected mentions from the source opinions. The relevance field describes the issue. No independent reporter validation or external retrieval was performed. These inputs can reveal authorities unavailable at prediction time. Assess with independent retrieval. Counts describe dataset composition only.
Rebuild from repository root with scripts/judgesim_pilot/civil_split_v4.py using the original ledger, local corpus and Mixed edition.
""")
art=Path('judge-simulation/artifacts')
target=art/'JudgeSim-V4-Civil-Split.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Mixed.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'civil_split_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==rows
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
print(report)
