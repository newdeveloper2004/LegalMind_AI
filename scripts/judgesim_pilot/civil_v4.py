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
old=base/'structured_v4_conditional'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Conditional.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if name.endswith(('conditional_audit.jsonl','balance_audit.jsonl','relief_audit.jsonl')) or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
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
 assert w in t[:a] and w not in f,k
 seen.add(f);prior.add(k)
 cs=x['draft']['unassigned_authorities']
 cites=[cs[-1]['citation']] if cs else []
 assert all(c in t for c in cites)
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=req[0]['current_request']) for c in cites])
 y=dict(decisions=dec,authorities_in_judgment=cites)
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(row_index=len(rows)-1,judgment_id=k,kind=kind,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=offsets,order_offsets=[a,b],order=x['court_order'],reason_anchor=w,citations=cites,pool_index=pool.index(k),context=t[max(0,a-550):a]))
A='Allowed';Deny='Dismissed'

annotations="""10|CR 525/2013|Mushtaq Ahmad and others|Challenge section 12(2) relief and appellate decree|Maintain decrees with costs throughout. Recover Rs.10,00,000 special costs as land revenue arrears, deposit with Akhuwat Foundation, place receipt on record and send Foundation a copy
54|ICA 01/2016|Federal Revenue Alliance Employees’ Union|Reverse judgment of 01.12.2015 in FBR registration challenge|Maintain judgment under IRA 2008. Union may apply afresh to RTU for registration under IRA 2012 for independent consideration
82|WP 110-R/2010|Muhammad Saleem and others|Challenge settlement authority order of 20.04.2010 declining implementation of decree|Leave order intact with costs
86|WP 4558/2016|Riaz Akbar and another|Seek regularization of employment|Decline regularization
87|Writ petition|M/s H.J (Pvt) Ltd and another|Reverse refusal of leave to defend and deletion of petitioner No.2|Maintain order dated 20.11.2021 on both applications
101|Writ petition|Nishan Ahmad alias Zeeshan|Challenge rent judgments of 21.01.2021 and 09.04.2021|Reject in limine as not maintainable
108|Section 133 reference|Commissioner Inland Revenue, Large Taxpayers Unit, Lahore|Obtain determination of proposed income tax questions|Dismiss reference. Office to send sealed copy to Appellate Tribunal under section 133(5)
113|EFA 33799/2022|M/s Pride Associates (Pvt.) Ltd. and others|Challenge executing court order of 25.04.2022 on consent decree|Leave execution order intact
126|CR 476/2015|Muhammad Sagheer|Reverse rejection of pre-emption claim|Maintain lower court decisions
188|Appeal|Misbah ud Din|Challenge refusal to reopen ex parte decree dated 11.12.2023|Maintain refusal dated 11.03.2024
190|Civil revision|Mst. Naseem through legal representatives|Challenge order summoning attesting witnesses of agreement dated 04.03.2017|Reject in limine as premature
247|CR 115/2018|Pakistan Broadcasting Corporation and others|Challenge appellate decree dated 14.12.2017 on limitation|Leave dismissal of appeal intact without costs
283|FAO 104/2017|Defence Housing Authority|Reverse refusal dated 14.06.2017 to recall injunction|Maintain injunction without costs
313|Civil appeal|NLC|Challenge liability for fatal road accident|Maintain High Court judgment of 26.04.2006 with costs throughout
321|WP 3471/2017|Shahzad Ahmed and others|Upgrade Assistant, UDC and LDC posts in FBR|Decline writ directing upgrades
335|CR 203/2017|Federal Board of Intermediate and Secondary Education|Challenge concurrent orders concerning reopening of ex parte decree|Maintain concurrent orders without costs
343|WP 3048/2019|Dr. Farmanullah Wazir|Challenge Syndicate decision of 26.08.2019 on monetization|Decline relief without costs
396|WP 38586/2021|Muhammad Nasir|Reverse disciplinary dismissal dated 10.01.2019 and appellate rejection|Dismiss in limine. Service dismissal stands
401|Appeal|M/s Sangam Enterprises and others|Challenge refusal of interim injunction dated 05.07.2018|Maintain refusal without costs
435|WP 25/2021|Muhammad Azeem and others|Reverse rejection of Order VII Rule 11 application|Maintain rejection. Petitioners to pay respondents 1 and 2 Rs.25,000 costs under section 35(1)(iii) CPC
438|Writ petition|Ayyaz Ahmad and others|Challenge interim Punjab Property Tribunal order dated 09.09.2026|Reject in limine as not maintainable
458|WP 168260/2018|Muhammad Nawazish Ali Pirzada|Challenge respondent No.4’s Senate nomination proceedings|Dismiss for want of standing without costs
503|ICA 811/2015|Abdur Rashid through legal representatives|Challenge single judge judgment of 22.05.2015 regarding evacuee land|Dismiss appeal. Set aside subsequent allotment to Sultana Begum and others. Resume both sets of land in paragraphs 2 and 3 for State. Notified Officer to retrieve immediately for lawful disposal. Send copy to Chief Secretary Punjab, Chief Commissioner and Notified Officer|Appellants and Sultana Begum group
528|WP 2363/2017|Najeeb Ullah Durrani and another|Challenge SECP investigative notices of April to June 2017|Decline intervention at initial investigation stage
534|WP 2542/2016|Dr. Muhammad Irfan Memon|Seek continuation of contractual assistant professorship|Maintain noncontinuation without costs. Preserve defence without prejudice in any later recovery suit by institute
547|WP 20953/2010|Gharibwal Cement Limited|Seek enforcement of state land purchase agreement|Refuse enforcement
606|Civil Petition 367-K/2016|Haji Khan Bhatti|Seek leave over reserved District Council seat eligibility|Refuse leave and maintain judgment
616|WP 3402/2016|Shafique Ahmed Khan and Saima Shafique|Challenge eviction and seek undertaking against transfer|Maintain concurrent eviction decisions without costs or restraint on transfer
622|WP 20532/2019|Mirza Rauf Ahmed|Challenge eviction order of 11.10.2018|Leave eviction intact
660|WP 859/2021|Muhammad Ayub|Challenge refusal to reject plaint under Order VII Rule 11|Dismiss as not maintainable. Maintain order of 21.11.2020
668|WP 7039/2015|Chief Executive Officer MEPCO and another|Challenge electricity billing decisions and jurisdiction of Electric Inspector|Maintain impugned orders
681|WP 4523/2021|Ministry of Interior Employees Co-operative Housing Society|Challenge restoration of allotment of plot 557 G-16/3|Society must comply with order of 29.06.2017. Lashari heirs to pay any development charges and additional land cost applicable to similarly situated 1999 allottees. No costs|Society and legal heirs of Muhammad Anwar Khan Lashari
705|WP 3645/2018|M/s Amun Petroleum|Challenge NHA letter dated 04.09.2018 relating to filling station NOC|Maintain letter without costs
707|WP 4215/2019|Khalid Hussain|Challenge NIRC Full Bench decision of 01.11.2019 concerning service dismissal|Reject in limine
753|WP 1256/2025|Umar Akbar Ali Ghumman|Challenge interim family maintenance dated 06.03.2025|Maintain Rs.15,000 monthly for respondent No.1 from December 2024 and Rs.30,000 per minor. Send judgment to Family Court Islamabad East to decide maintenance suit preferably within two months|Mst. Maria Javed Cheema and two minors
782|WP 1756/2018|Attock Gen Limited|Invalidate notice of 21.03.2018|Decline premature constitutional intervention
787|WP 3878/2021|Khalid Mehmood Kiani|Challenge civil court order dated 02.05.2021 in execution proceedings|Dismiss in limine. Petitioner to pay Rs.10,000 costs to Eidhi Foundation and place deposit receipt on record"""
for line in annotations.splitlines():
 i,p,n,q,r,*z=line.split('|');i=int(i);start(i)
 if i==435:
  offsets=[[t.index('The petitioners are aggrieved'),offsets[0][1]]]+offsets[1:]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
 if i==401:
  offsets=offsets+[[offsets[-1][1],t.index('Steel Corepipe Industry;')+len('Steel Corepipe Industry;')]]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
 if i==313:w=span('In the instant case as well, the Plaintiff','vicariously liable.')
 if i==435:w=span('Nonsuiting respondents','fair trial and due process.')
 if i==458:w=span('The above discussion leads us','before the Returning Officer.')
 if i==668:w=span('Kamal Food case referred above','Section 26(6) of the Act of 1910.')
 if i==705:w=span('it was held inter alia that no writ','contractual liability.')
 pair(p,n,q,Deny,r+'.',z[0] if z else None)
 finish('dismissed')

extra="""26|Naveed Nazeer|Challenge NADRA orders dated 20.05.2022, 31.03.2022 and 17.12.2021|Reject as not maintainable|Learned counsel for the petitioner has failed to point out any violation|available to the petitioner.
66|M/s Muslim Industry and others|Challenge DGTO order of 19.08.2020 on corporate voter list|Maintain DGTO order without costs|The D.G.T.O. did not commit|corporate class members.
75|Joint Venture of M/s Kamal Nasir Khan (Pvt.) Ltd. and others|Challenge NHA technical bid decisions of March 2022|Reject as not maintainable without costs|This shows that a bidder|redressal of its grievances
76|Mahmood Textile Mills Limited|Exclude opposing witnesses and documents for failure to submit witness list|Permit evidence on date set by Gas Utility Court|The non-submission of list of witnesses|for recording of evidence.
78|Mohammad Shafeeq and others|Challenge dismissal of WP 406/2020 on pension and commutation|Dismiss appeal as not maintainable. Preserve recourse against PIAC before appropriate forum|the relationship between PIAC|conditions of their service.
88|Chaudhary Wajid Ayub and Khurram Zeb Khan|Reverse dismissal of election petition 53/2016|Uphold tribunal order of 17.10.2016 without costs|As regards the plots in the Jammu|no evidentiary value.
92|Malik Muhammad Ramzan Sabir|Challenge rent appellate decree of 14.02.2017|Leave decree intact without costs|I do not find any jurisdictional infirmity|appellate Court.
105|Shafique Ahmed Qureshi|Challenge conditional leave to defend granted to respondent No.1|Maintain leave conditional on Rs.13,00,000 surety bonds with one surety satisfactory to trial court. No costs|By reason of the aforementioned|Trial Court.
131|Tasneem Fatima|Seek restoration of plot allotment and possession|Reject as not maintainable without deciding merits. Preserve appropriate forum|it is held that petition in terms of Article 199|Charitable Endowment Act, 1890
138|Syed Akhlaq Hussain|Seek proforma promotion at NADRA|Dismiss as not maintainable|This fact has made the relationship|conditions of his service.
140|Mst. Samina Naz and others|Challenge citizenship conditions and foreign student treatment|Decline writ relief without costs|After the renunciation of Mst.|nationality by her.
159|Ejaz Manzoor Chaudhary|Challenge appointment of federal workplace harassment ombudsperson|Dismiss with Rs.50,000 costs|As the petitioner has failed to point out|appointment of respondent No. 1
230|Sabir Ali|Challenge partial decrees for recovery of dowry articles|Maintain concurrent findings|This Court while exercising constitutional jurisdiction does not ordinarily|may also be possible.
241|Shahbaz Anwar|Challenge suspension during PEEDA process|Reject in limine as premature|Since the petitioner has only challenged|at this stage.
242|Commandant Khyber Pakhtunkhwa Constabulary and another|Seek leave against service tribunal ruling concerning Amir Ullah Islam|Refuse leave on limitation and merits|the petitioner-side has committed|with all convenience.
442|Muhammad Aurangzeb|Revise concurrent dismissal of pre-emption suit at Bhalwal|Maintain lower decisions without costs|Learned counsel for petitioners has failed|revisional jurisdiction.
445|Rana Adnan Ali|Challenge banking recovery decree on limitation|Uphold decree dated 04.12.2013 without costs|we, in the exercise of appellate jurisdiction|against the appellant.
489|Maj. (R) Matloob Ahmed Baig|Challenge OGDCL appeal decision of 27.07.2018|Reject as not maintainable without reaching merits. Preserve competent court remedy|The employees, therefore, who do not fall|Service Regulations, 1994
511|M/s Performance Automotive Private Limited and others|Challenge interim injunction dated 15.10.2020|Maintain order. Appellant to pay Rs.25,000 costs to respondent No.1 within 15 days|holding on to a substantial amount|perspective of equity.
527|Shakeel Ahmed and others|Challenge dismissal of WP 208/2022 on NESPAK service letters|Reject appeal in limine without addressing merits before competent forum|the principle of Master and Servant|competent jurisdiction.
529|Dr. Zahid Hussain Zahid|Recover three months’ unpaid salary from Imperial College|Sustain preliminary objection and dismiss as not maintainable|Mere fact that Imperial College|199(5) of the Constitution
530|Muhammad Nadeem|Reverse dismissal of writ against nonrenewal of PPAF contract|Maintain dismissal without costs. PPAF may decide pending representations of 16.08.2020 and 23.08.2020|Since the appellant’s employment with PPAF|appellant’s writ petition.
554|Razi|Challenge NIRC full bench decision on birth year|Maintain appellate order of 25.10.2016 without costs|there is a general tendency|service career.
557|Muhammad Bashir|Challenge termination of employment at NESPAK|Dismiss as not maintainable. Preserve competent forum challenge|the learned counsel for the Petitioner has failed to cross|maintainability of this petition.
609|M/s COMCEPT (Pvt.) Ltd. and another|Challenge concurrent findings in second appeal|Maintain decree without costs|There is absolutely no question of law|on the record.
610|Abdul Ghaffar|Challenge decree concerning agreement Ex.P/2|Maintain judgment and decree without costs|PW-5 appeared and deposed|nothing in rebuttal.
726|Javaid Iqbal Butt|Challenge order and decree dated 30.06.2017 on respondent No.4’s application|Maintain concurrent decisions without costs|The concurrent findings of fact are against the petitioner|error of jurisdiction.
734|Dr. Pir Bakhsh Khan through legal representatives|Challenge Board of Revenue settlement order dated 22.12.2014|Maintain settlement order|Learned counsel for the petitioners has not pointed out|interference by this Court.
793|Zohaib Arif|Seek section 43 inquiry before society elections and challenge election advertisement|Decline writ intervention. Inquiry remains within Chief Commissioner ICT jurisdiction|Regarding the inquiry under Section 43|ICT, Islamabad.
797|Pakistan Telecommunication Company Ltd.|Challenge NIRC Full Bench order concerning respondent No.1’s dues|Maintain order with costs throughout|For instance, in the case at hand|period of a decade.
803|Muhammad Riaz Ahmad|Challenge marriage expense award on appeal|Dismiss in limine. Maintain Rs.1,00,000 as reduced on appeal|The amount granted by the learned appellate Court|constitutional jurisdiction."""
for line in extra.splitlines():
 i,n,q,r,l,h=line.split('|');i=int(i);start(i)
 w=span(l,h) if i!=159 else span("The essential grounds for issuing","not been followed.")
 pair('Current proceeding',n,q,Deny,r+'.')
 finish('dismissed')

start(261)
offsets=[[t.index('Facts of the case in brief are that appellant obtained'),t.index('The appellant filed petitions for leave')]]
f=t[slice(*offsets[0])].strip()
w=span('It, therefore, follows that the case of the appellant','charged accordingly.')
pair('Civil Appeal 613/2014','M/s Lagarge Pakistan Cement Company','Challenge stamp duty assessment and penalty','Partly allowed','Maintain underlying duty. Replace fivefold penalty with twice the deficient portion of duty.',reason='Article 15 applies to the instrument, but the court considered the fivefold penalty excessive.')
pair('Civil Appeal 614/2014','M/s Lagarge Pakistan Cement Company','Challenge adverse ruling in connected mortgage duty litigation',Deny,'Leave connected judgment undisturbed.')
finish('mixed')
start(742)
offsets=offsets+[[t.index('Through Writ Petition No.80-R'),t.index('Brief facts of this petition are that the petitioners are occupants')]]
f='\n'.join(t[l:r].strip() for l,r in offsets)
w=span('The case of the respondents is not covered','ambit of pending proceedings.')
for p in ['37-R','38-R']:
 pair('WP '+p+'/2016','Province of Punjab','Challenge restoration of land allotment and alternative adjustment by order of 16.11.2015',A,'Set aside orders to the extent of allotment to Mukhbars and alternate allotment or adjustment by ADC(G) for lack of jurisdiction.','Mukhbars and recipients of alternative adjustment')
pair('WP 80-R/2016','Occupant petitioners','Challenge order and seek transfer of occupied property',Deny,'Dismiss only to extent of claim for allotment of evacuee land.',reason=span('As the petitioners have not come','through extraordinary constitutional jurisdiction as they come to the Court with soil hands.'))
finish('mixed')
start(353)
w=w[w.index('As the service rules'):]
for p,n,q in [('4246','Abdul Waheed','Challenge PARC disciplinary show cause notice of 20.11.2017'),('4250','Abdul Waheed','Obtain qualification allowance'),('4274','Tauqeer Ahmed Khan Niazi','Obtain completed service book and prevent adverse action'),('4274','Arif Khan','Obtain completed service book and prevent adverse action')]:
 pair('WP '+p+'/2017',n,q,Deny,'Dismiss in limine. Preserve recourse to appropriate forum.')
finish('dismissed')
start(127)
offsets=[[t.index('Relevant facts are that respondents'),offsets[-1][1]]]
f=t[slice(*offsets[0])].strip()
pair('Main writ petition','Syed Sibt Hassan','Challenge appellate award of Rs.4,000,000 dower',Deny,'Maintain appellate decree of 27.10.2021.','Saba Batool',span('However, during cross-examination he categorically','were also made by him.'))
pair('WP 75369/2021','Saba Batool and co-petitioner','Increase maintenance or alternate dowry value',Deny,'Dismiss connected writ without enhancement.',reason='The connected petitioners requested withdrawal. The operative order dismisses both writs.')
finish('dismissed')
start(794)
offsets=[[offsets[0][0],t.index('The learned counsel for the Petitioner argued that the impugned order')]]
f=t[slice(*offsets[0])].strip()
pair('WP 1331/2025','Hassan Najam','Reduce monthly maintenance to Rs.50,000, change visitation and conveyance terms, permit direct expenses and local schooling, rehear maintenance and seek vehicle return or offset',Deny,'Maintain interim terms including Rs.200,000 monthly by the 14th, USD 456 school fee and Rs.5,000 conveyance. No variation or vehicle offset granted.','Minor daughter and parents')
pair('WP 1454/2025','Natalia Najam and another','Increase interim maintenance to Rs.400,000 monthly',Deny,'Maintain existing Rs.200,000 monthly interim award.','Minor daughter')
pair('CM 1945/2025 in WP 1331/2025','Hassan Najam','Suspend order of 17.05.2025',Deny,'Dismiss as infructuous without suspension.',reason='The order was not specifically challenged and both main writs were dismissed.')
finish('dismissed')
def direct(key,left,right,order,reason,end,citation=None):
 text=D[key]
 l=text.index(left);r=text.index(right,l);o=text.rindex(order)
 h=text.rindex(reason,0,o);j=text.index(end,h)+len(end)
 assert l<r<=h<j<=o and key not in pool and key not in prior and key not in L
 pool.append(key)
 L[key]=dict(facts=text[l:r].strip(),facts_offsets=[[l,r]],order_offsets=[o,len(text)],court_order=text[o:].strip(),source_sha256=sha(text.encode()),source_url=next(d['source_url'] for d in cat if d['judgment_id']==key),draft={'unassigned_authorities':[dict(citation=citation)] if citation else []},reason_candidate={'quote':text[h:j]})
 start(len(pool)-1)
direct('SCP-2015-1349','By the impugned judgment dated 31.05.2006','In support of his arguments','We, therefore, allow Civil Appeal','Therefore, in the absence of any proof','Section 34 of the Act.','1984 SCMR 1043')
n='Mst. Nasreen Zahra'
pair('CA 1011/2006',n,'Obtain interest on acquisition compensation under section 34',A,'Allow to the extent of section 34 interest on compensation.','Government of the Punjab')
pair('CA 2786/2006','Government of the Punjab','Challenge compensation award at Rs.20,000 per marla',Deny,'Leave award of 26.08.1998 undisturbed.',n,span('The Award in this case','by filing C.A.No.2786 of 2006.'))
pair('CP 538/2006',n,'Challenge refusal of interest without pressing enhancement',A,'Convert to appeal and allow on the same section 34 terms.','Government of the Punjab')
finish('mixed')
direct('LHC-2025-2275','This judgment shall govern','In this view of the matter, a joint request','The nutshell of above discussion','As per respective mutations','construction of Airport in the near past.')
for num in [80,63,86,96,97,98,99,100]:
 owner=num<90
 pair(f'RFA {num}/2008',('Muhammad Yaqoob Khan' if num==80 else 'Landowner appellants') if owner else 'Beneficiary department','Seek enhanced land compensation' if owner else 'Challenge uniform compensation across land classes',Deny if owner else 'Partly allowed',('Dismiss with modification. ' if owner else 'Modify award. ')+'Fix Maira at Rs.3,50,000 and Ghairmumkin at Rs.2,00,000 per Kanal. Retain 15% compulsory acquisition charges. No order as to costs.','Beneficiary department' if owner else 'Landowners')
finish('mixed')
out=base/'structured_v4_civil'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
def counts(rs):
 return dict(collections.Counter(d['verdict'] for r in rs for d in json.loads(r['messages'][2]['content'])['decisions']))
assert rows[:379]==read(old/'simulation_train.jsonl')
assert len(seen)==len(rows)==379+len(audit)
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
save('civil_audit.jsonl',audit)
report=dict(training_cases=len(rows),new_cases=len(audit),categories=dict(collections.Counter(e['kind'] for e in audit)),combined=counts(rows),added=counts(rows[379:]),empty_citations=sum(not e['citations'] for e in audit),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 civil remedies
Use simulation_train.jsonl alone. The first 379 examples reproduce V4 Conditional. The audit contains answers and must stay outside prompts.
Mixed means different verdicts in one judgment. Dismissals include procedural dismissals. For WP 75369 the withdrawal request is recorded separately from the court's dismissal. In WP 80-R the dismissal is limited to allotment. The stamp duty appeals follow the operative appeal numbers.
Audit offsets refer to cleaned full_text, zero based, end exclusive. Null reason offsets indicate summaries. Party groups use procedural roles when necessary.
Citation strings are selected mentions from the source opinions. The relevance field describes the issue. No independent reporter validation or external retrieval was performed. These inputs can reveal authorities unavailable at prediction time. Assess with independent retrieval. Counts describe dataset composition only.
Rebuild from repository root with scripts/judgesim_pilot/civil_v4.py using the original ledger, local corpus and conditional edition.
""")
art=Path('judge-simulation/artifacts')
target=art/'JudgeSim-V4-Civil.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Conditional.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'civil_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==rows
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
print(report)
