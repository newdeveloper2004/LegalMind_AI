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
old=base/'structured_v4_relief'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Relief.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if name.endswith(('balance_audit.jsonl','relief_audit.jsonl')) or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
pool=[k for k,x in L.items() if k not in prior and x['facts'] and x['facts'] not in seen]
def get(i):return L[pool[i]]
pat=r'subject to|provided that|failing|on furnishing|on payment|on deposit|in default|in the event|on condition|unless|if .*?fail'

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
 if k==pool[662]:cites=[]
 if k==pool[261]:cites=['PLD 2009 Lahore 362']
 assert all(c in t for c in cites)
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=("Sentencing policy under section 9(b)" if k==pool[261] else req[0]["current_request"])) for c in cites])
 y=dict(decisions=dec,authorities_in_judgment=cites)
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(row_index=len(rows)-1,judgment_id=k,kind=kind,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=offsets,order_offsets=[a,b],order=x['court_order'],reason_anchor=w,citations=cites,pool_index=pool.index(k),context=t[max(0,a-550):a]))
A='Allowed';Deny='Dismissed'
start(15)
end=t.index('filed by him. Learned')+len('filed by him.')
offsets=offsets+[[offsets[-1][1],end]]
f='\n'.join(t[l:r].strip() for l,r in offsets)
for j,h,n in [(381,405,'Muhammad Ashraf Tiwana'),(382,401,'Mansur Ahsan'),(383,395,'Sohail Najeeb')]:
 pair(f'ICA {j}/2016','Securities and Exchange Commission of Pakistan','Reverse setting aside of termination letter',A,'Restore termination and dismiss employee’s writ petition.',n)
 pair(f'ICA {h}/2016',n,'Obtain back benefits',Deny,'No back benefits.',reason=span('In so far as the case of employees','Hand Book, 2007.'))
pair('ICA 432/2016','Rana Mustafa Yousaf Khan','Reverse dismissal of termination challenge',Deny,'Maintain dismissal of writ petition and termination.')
finish('mixed')
start(339)
w=span('Once such prolonged cohabitation','upon valid seclusion.')
pair('WP 5288/2019','Mst. Saima Sarwar','Challenge limited recovery of dower and ornaments',A,'Set aside nonconsummation findings. Partially decree suit for half of the constructed five-marla house or Rs.750,000 alternatively, reflecting surrender of 50% of deferred dower on khula.')
pair('WP 15233/2018','Respondent No.3','Dismiss wife’s suit entirely',Deny,'Refuse total dismissal. Preserve wife’s partial recovery.','Mst. Saima Sarwar')
finish('mixed')
for i,n,p,h,j in [(745,'Rehmat Ali','553-J/2019','Mumtaz Bibi','194/2019'),(804,'Akmal','55/2009','Muhammad Azam','348/2008'),(779,'Muhammad Usman','2331/2010','Muhammad Yousaf','2459/2010'),(831,'Muhammad Aslam','22010/2022','Bashir Ahmed','22009/2022')]:
 start(i)
 if i==745:w=span('Hence, being perceptive','had not witnessed the occurrence.')
 if i==831:w=span('Even otherwise, a motive is but','solely on the alleged motive.')
 if i==779:w=span('In view of material improvements and contradictions','trial court as well.')
 pair('Criminal Appeal '+p,n,'Challenge conviction and sentence',A,'Set aside conviction and sentence. Acquit and '+('discharge surety on suspended sentence.' if i==804 else 'release forthwith unless required in another case.'))
 if i in (779,831):
  pair('Murder Reference '+('527/2010' if i==779 else '79/2022'),'Referring trial court','Confirm death sentence',Deny,'Answer reference in the negative. Do not confirm death sentence.',n,reason='The conviction supporting the death sentence has been set aside.')
  pair('Criminal Appeal '+j,h,'Reverse acquittal of co-accused',Deny,'Maintain acquittal.','Muhammad Saeed' if i==831 else 'Imran-ul-Hassan, Ghulam Shabbir, Faiz-ul-Hassan, Manzoor Ahmad and Zahoor Ahmad')
 else:pair('Criminal Revision '+j,h,'Enhance sentence',Deny,'Refuse enhancement.',n,'Acquittal leaves no sentence to enhance.')
 finish('mixed')
start(899)
w=span('there was no link established through any corroborated evidence','benefit of doubt in this case.')
for p,n in [('Criminal Appeal 166','Mst. Ayesha Bibi'),('Criminal Appeal 172','Javed Shah'),('Jail Appeal 169','Jihad Ali'),('Jail Appeal 170','Mst. Ayesha Bibi')]:
 pair(p+'/2015',n,'Reverse conviction under judgment dated 30.09.2015',A,'Set aside judgment as to appellant and acquit in FIR 323 of 14.06.2011.')
pair('Criminal Revision 92/2015','Muhammad Khalid','Enhance sentences',Deny,'Decline enhancement.','Mst. Ayesha Bibi, Jihad Ali and Javed Shah','No defect was shown warranting enhancement and the convictions have been set aside.')
pair('Criminal Appeal 183/2015','Muhammad Khalid','Reverse acquittal of Sajjad Ahmad',Deny,'Leave acquittal intact.','Sajjad Ahmad','Complainant identified no legal defect or missing ground in the acquittal.')
finish('mixed')
for i,n,q,r in [
(262,'M/s Butt Flour Mills','Challenge withholding of rebate/security','Set aside order dated 22.03.2017. Release rebate/security if other requisite documents prove exports and cash export proceeds. Do not require SWIFT messages.'),
(357,'Faheem Fayyaz and others','Seek Time Scale Personal Upgradation','Set aside order of 08.06.2026. Competent authority to extend upgradation subject to prescribed eligibility and implement consequences according to law. No costs.'),
(427,'Crescent Star Insurance Limited','Challenge SECP hearing notice','Set aside notice. Commission may issue direction under section 62 read with 63(2)(d) and on noncompliance initiate section 63(1) proceedings read with 63(2)(d).'),
(856,'Muhammad Ilyas Bhatti','Obtain pension arrears','Pay arrears subject to availability of funds upon Finance Division approval.'),
(888,'Muhammad Sajjad','Challenge stamp duty on inherited partition share','Set aside orders of 14.03.2025 and 05.04.2025 only as to 2% duty. Modify paragraph 6 of judgment of 20.12.2024. Trial court to prepare decree sheet on payment of Rs.500 fixed duty and satisfaction of remaining legal and procedural requirements.')]:
 start(i)
 if i==427:w=span('In the instant case, there is a clear breach','colourable exercise of jurisdiction by the Commission')
 if i==856:w=span('The Respondent No.2 has expressed willingness','Letter dated 28.03.2025.')
 pair('Writ petition',n,q,A if i!=856 else 'Disposed with directions',r)
 finish('conditional')

bails="""21|Sikandar Hayat|200000|1|appeal
23|Ikram Hussain Abbasi|50000|1|19.05.2022
25|Hashmat Hussain|50000|1|19.04.2022
117|Ihtisham Riaz|500000|2|
184|Malik Muhammad Asim|100000|2|confirm
210|Salman Farooq|500000|1|
238|Muteen-ur-Rehman;Muhammad Saleem;Imran alias Mani;Tayyab;Rana Nisar|100000|1|29-10-2021
242|Abbas Khan|100000|1|
245|Muhammad Hayat|200000|1|
265|Gul Muhammad|200000|1|appeal
286|Muhammad Hassan|100000|1|
453|Asif Ali Zardari|10000000|1|medical
473|Habib-ur-Rehman|200000|1|
536|Syed Mohsinain Shah;Syed Faramin Hussain|200000|1|
571|Muhammad Abbas|200000|1|
573|Asia Bibi|100000|1|
609|Rukhsana Bibi|100000|1|25.02.2022
650|Mst. Asiya|200000|1|appeal
662|Muhammad Nadeem|100000|1|
683|Said Nabi|200000|1|appeal
718|Irfan Masih|200000|1|
723|Abid alias Chirri|200000|2|
725|Muhammad Shakeel|1000000|2|
748|Bashir Ahmad|500000|2|
810|Ashfaq Ahmed|50000|1|02.08.2022
814|Saad Sumair|500000|2|cash
823|Babar Hussain|500000|2|
829|Muhammad Hamza|100000|1|
836|Nematullah|50000|1|18.04.2022
854|Nadia Nayab Sheikh|100000|1|
855|Imtiaz Ali|100000|1|"""
for line in bails.splitlines():
 i,n,amt,count,mode=line.split('|');i=int(i);start(i)
 o=x['court_order']
 assert amt in o.replace(',','') and ('two sureties' if count=='2' else 'one surety') in o.replace('sure ty',''),i
 if i in [286,718]:
  end='10 years’ imprisonment.' if i==286 else 'since then there is no progress in the trial.'
  h=offsets[-1][1];offsets=offsets+[[h,t.index(end,h)+len(end)]]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
 if i==238:
  offsets=offsets[:-2];f='\n'.join(t[l:r].strip() for l,r in offsets)
 if i==242:
  offsets=[[t.index('This is second post-arrest'),t.index('by observing as under')],[t.index('The request of the petitioner for release on bail on the statutory ground'),t.index('Heard the learned counsel for the petitioner')]]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
  w=span('the prosecution witnesses were absent','part of the petitioner.')
 if i==238:w=span('After going through the FIR and evidentiary material','and not section 365 PPC')
 if i==473:w=w[w.index('In the given circumstances'):]
 if i==571:w=span('There is no evidence that the petitioner is beneficiary','section 497 Cr.P.C.')
 if i==609:w=span('The disclosure of the co-accused before','commission of the present occurrence.')
 if i==650:w=span('She is otherwise a woman','Section 497 Cr.P.C.')
 if i==683:w=span('In these circumstances, coupled with the fact','concession of bail.')
 if i==748:w=span('Investigation qua him is complete','beneficial purpose at this stage.')
 if i==810:w=span('Furthermore, the allegation of making firing','relief of pre-arrest bail.')
 if i==836:w=span('In view of above tentative assessment, it is observed','cannot be ruled out')
 if i==453:w=span('the Medical Board which has explicitly mentioned','detention could be fatal.')
 pre=mode not in ('','appeal','medical')
 q='Confirm interim pre-arrest bail' if pre else 'Seek post-arrest bail'
 if i==453:q+=' on medical grounds in Reference 13/2019'
 if i==718:q+=' for trial delay'
 if mode=='appeal':q='Seek leave to appeal denial of post-arrest bail'
 r='Confirm interim pre-arrest bail' if pre else 'Grant post-arrest bail'
 if mode=='appeal':r='Convert petition to appeal, set aside challenged order and grant post-arrest bail'
 if mode=='medical':r+=' on medical grounds'
 if mode[:1].isdigit():assert mode in o;r+=' of '+mode
 r+=' on '+('fresh ' if 'fresh' in o else '')+'bond of Rs.'+format(int(amt),',')
 if mode=='cash':r+=' or cash in lieu under court policy'
 r+=' plus '+('two sureties each' if count=='2' else 'one surety')+' in the same amount to the satisfaction of the '+('Accountability Court' if i==453 else 'trial court')+'.'
 if i==473:r+=' Noncooperation delaying trial counts as misuse. State may apply for cancellation.'
 if i==571:r+=' If petitioner or anyone acting on his behalf delays trial, State or complainant may petition trial court for cancellation under section 497(5).'
 if i==718:r+=' Trial court to conclude expeditiously, preferably within three months of certified copy receipt.'
 if i==117:r+=' Trial court to conclude expeditiously, preferably within four months of copy receipt. Trial court may cancel bail for delay caused by petitioner or someone acting on petitioner’s behalf.'
 if 'tentative' in o:r+=' Observations are tentative.'
 for person in n.split(';'):pair('Bail proceedings',person,q,A,r)
 finish('bail')

start(314)
w=span('It has not proved beyond reasonable doubt','Tabraiz Hussain and Asad Imran.')
for p,n in [(142,'Ashfar Ahmed'),(150,'Tabraiz Hussain'),(149,'Asad Imran')]:
 pair(f'Criminal Appeal {p}/2023',n,'Reverse conviction and sentence dated 01.04.2023',A,'Set aside conviction and sentence. Acquit on benefit of doubt and release forthwith unless required in another case.')
pair('Murder Reference 08/2023','Referring court','Confirm death sentence',Deny,'Answer in negative. Do not confirm death sentence.','Ashfar Ahmed')
pair('Criminal Appeal 200/2023','Nasir Iqbal','Reverse acquittals',Deny,'Maintain both acquittals.','Ibrar Ahmed and Farhat Mehmood',span('The complainant’s Page-19 appeal','full-fledged trial.'))
pair('Criminal Revision 84/2023','Nasir Iqbal','Enhance sentences',Deny,'Decline enhancement after acquittal.','Tabraiz Hussain and Asad Imran')
finish('mixed')
start(612)
for n,r in [('Allah Rakha alias Mithu','Discharge sureties.'),('Muhammad Javed','Release forthwith unless required in another criminal case.')]:
 pair('Criminal Appeal 17661/2019',n,'Challenge judgment of 28.02.2019',A,'Set aside conviction and sentence and acquit. '+r)
pair('Criminal Revision 18883/2019','Muhammad Afzal','Enhance sentences and compensation',Deny,'Reject both enhancements following acquittal.','Allah Rakha alias Mithu and Muhammad Javed')
finish('mixed')
start(645)
offsets=[[t.index('Through this judgment we will decide'),t.index('According to the complainant’s')]]
f=t[slice(*offsets[0])].strip()
for n,r in [('Zulqarnain Hussain Shah','Release forthwith unless required in another matter.'),('Iftikhar Hussain Shah','Discharge surety.')]:
 pair('Criminal Appeal 224/2018',n,'Reverse judgment dated 19.12.2018',A,'Set aside judgment and acquit. '+r)
pair('Murder Reference 01/2019','Referring court','Confirm death sentence',Deny,'Answer in negative. Do not confirm death sentence.','Zulqarnain Hussain Shah')
for n,q in [('Iftikhar Hussain Shah','Reverse acquittal under section 302(b)'),('Zulqarnain Hussain Shah','Reverse acquittal under sections 324, 337-F(ii), 148 and 149'),('Four other acquitted co-accused','Reverse acquittals on all charges')]:
 pair('Criminal Appeal 21/2019','Syed Lal Hussain Shah',q,Deny,'Maintain acquittal.',n)
pair('Criminal Revision 22/2020','Syed Lal Hussain Shah','Enhance section 337-F(ii) sentence',Deny,'No enhancement following acquittal.','Iftikhar Hussain Shah')
finish('mixed')
for i in [36,704]:
 start(i)
 for p,n in ([(105079,'Muhammad Nazim')] if i==36 else [(35447,'Riasat Ali'),(43773,'Asif Ali')]):
  pair(f'Criminal Appeal {p}'+('-J' if i==36 else '')+'/2017',n,'Challenge conviction and sentence',A,'Set aside conviction and sentence, acquit and release forthwith unless involved in another criminal case. Dispose of case property according to law and return trial record immediately.')
 h='Muhammad Ilyas' if i==36 else 'Umer Hayat'
 pair('Criminal Revision '+('105522/2017' if i==36 else '47259/2017'),h,'Enhance sentence',Deny,'Dismiss in limine. No enhancement following acquittal.','Muhammad Nazim' if i==36 else 'Riasat Ali and Asif Ali')
 pair('PSLA 105523/2017' if i==36 else 'Criminal Appeal 47243/2017',h,'Seek leave to challenge acquittals' if i==36 else 'Challenge acquittals',Deny,'Dismiss in limine. Acquittals remain intact.','Respondents 2 to 4 in PSLA' if i==36 else 'Respondents 2 to 5 in acquittal appeal')
 finish('mixed')
start(359)
w=span('the person who records dying declaration','potential risk of error.')
pair('Criminal Appeal 4-P/2014','Ali Gohar alias Gohar Zaman','Challenge conviction based on dying declaration',A,'Set aside judgment dated 02.10.2012 on benefit of doubt. Release forthwith unless required in another case.')
pair('Criminal Appeal 3-P/2014','Somaid','Reverse substitution of life imprisonment for death',Deny,'Decline restoration of death sentence.','Ali Gohar alias Gohar Zaman','The conviction on which the requested punishment depends cannot stand.')
finish('mixed')
start(391)
l=t.index('W.P.No.1734/2016 The petitioner-bank')
offsets=offsets+[[l,t.index('Hence, this writ petition.',l)+len('Hence, this writ petition.')]]
f='\n'.join(t[l:r].strip() for l,r in offsets)
w=span('the original lessee violated','reserved for agricultural purposes')
for p,n in [('681/2020','Punjab Provincial Cooperative Bank Limited'),('3893/2019','Abdul Saboor')]:
 pair('WP '+p,n,'Challenge land resumption and refusal of review',Deny,'Maintain cancellation of lease and resumption by State.')
pair('WP 1734/2016','Abdul Saboor','Challenge rejection of objections to execution',Deny,'Decline to set aside execution orders on subtenant’s objection.',reason=span('Once a tenant is always','challenge the title.'))
pair('WP 14962/2016','Province of Punjab','Recover arrears awarded to bank as true landlord',A,'Set aside appellate order of 06.04.2016. Accept Province’s appeal. Province may recover rent arrears from Abdul Saboor instead of bank.','Abdul Saboor')
finish('mixed')

start(741)
offsets=[[t.index('Zulfiqar, 40/41'),t.index('With a common thread, these are')]]
f=t[slice(*offsets[0])].strip()
w=span('Two .12 caliber casings','prosecution’s case qua Riaz Ahmed.')
pair('Criminal Petition 763-L/2016','Muhammad Ameer alias Kali','Challenge conviction and sentence',A,'Convert petition to appeal only as to this petitioner. Set aside judgment as to him and release forthwith unless otherwise lawfully detained.')
pair('Criminal Petition 763-L/2016','Riaz Ahmed','Challenge conviction and sentence',Deny,'Refuse leave and maintain conviction and sentence.')
pair('Criminal Petition 746-L/2016','Mst. Sabiran Bibi','Restore death penalties',Deny,'Decline leave. No restoration of death penalties.','Muhammad Ameer alias Kali and Riaz Ahmed')
pair('Criminal Petition 746-L/2016','Mst. Sabiran Bibi','Reverse acquittals',Deny,'Decline leave and leave acquittals intact.','Khizar Hayat and Muhammad Asif')
finish('mixed')
start(537)
w=span('The learned Assistant Commissioner has failed to consider','deprive the')
w=t[t.index(w):t.index('.',t.index(w)+len(w))+1]
pair('WP 2112/2020','Syed Zameer Hussain Kazmi','Challenge sealing of Masjid-o-Imam Bargah',A,'Set aside sealing order of 31.07.2020 and quash section 145 proceedings. Assistant Commissioner to de-seal forthwith subject to sureties by petitioner group, Syed Fiaz Hussain Shah group, newly added applicants or other related persons. Other forums unaffected.','Groups concerned with Imam Bargah')
pair('WP 2076/2020','Syed Zameer Hussain Kazmi','Quash proceedings under sections 107/150 Cr.P.C.',Deny,'Leave proceedings dated 18.07.2020 in force.','Petitioner and others',span('Determination of correctness or falsity','to plead their causes.'))
finish('mixed')
for i,n,q,l,r,s,h in [
(44,'Ghulam Sarwar Sindhu','Seek post-arrest bail',A,'Grant on Rs.10,000,000 bonds with two like sureties to satisfaction of Administrative Judge, Accountability Court Islamabad. Surrender passport to that court and place petitioner on Exit Control List.','The Executive Board of the N.A.B.,','post-arrest bail to the petitioner.'),
(371,'Tariq Mahmood','Seek post-arrest bail',A,'Grant on Rs.100,000 bonds with one like surety to trial court satisfaction. Observations tentative.','Nothing has been placed on record to indicate','released on bail.'),
(528,'Ehsan Ullah','Seek pre-arrest bail in FIR 650/26',A,'Grant on Rs.100,000 bonds with two like sureties to trial court satisfaction. If petitioner or someone acting on his behalf delays trial, State or complainant may seek cancellation before trial court under section 497(5). Observations tentative.','In these circumstances, no useful purpose','punishment before trial.'),
(535,'Khurram Manzoor and another','Reverse ex parte proceedings and refusal to reopen',A,'Set aside orders of 27.02.2019 and 05.04.2019. Parties to appear 23.06.2021 in Civil Court for listing suit and applications. Expedite and enforce costs provisions for further delay. Office to send judgment to MIT on ending clerk appearances and enforcing litigation costs.','But notwithstanding that the reasoning','correct the said error.'),
(594,'Sadaqat Ali Khan through legal representatives and others','Amend written statement',A,'Set aside orders dated 05.10.2019 and 13.02.2020. Permit amendment upon paying respondents Rs.10,000 costs. File within 15 days of first appearance before trial court. Decide suit expeditiously, preferably within three months.','Their approach was overly technical','bona fide clerical error.'),
(601,'Wazir Khan','Challenge appellate reversal of temporary injunction','Disposed as infructuous','Dismiss as infructuous. Impose Rs.100,000 costs on petitioner, recoverable as arrears of land revenue on nondeposit.','Given the petitioner’s sustained misuse','exemplary costs are justified.'),
(643,'Ahmad Khan','Recover vehicle on superdari',A,'Return vehicle on Rs.1,000,000 surety bonds with one surety to trial court satisfaction. No sale or transfer pending decision in FIR 370/25. Produce when required by competent court. Preserve rights of any better claimant.','Therefore, keeping the Subject Vehicle','without any fault on his part.'),
(673,'Qurban Ali','Seek post-arrest bail in FIR 826',A,'Grant on Rs.200,000 bond with one like surety to trial court satisfaction.','Before registration of present FIR','in support of allegations'),
(896,'Imran Ahmad Khan Niazi','Seek post-arrest bail in SJC1/T/01/2024',A,'Grant on Rs.10,00,000 bonds with two like sureties to trial court satisfaction. Attend every hearing unless specifically exempted. Prosecution may seek recall under section 497(5) on misuse.','the principles of consistency as well as','case of further inquiry')]:
 start(i)
 if i==601:
  offsets=[[t.index('This Civil Revision was filed'),t.index('During today’s proceedings')]]+offsets[:4]
  f='\n'.join(t[l:r].strip() for l,r in offsets)
 w=span(s,h)
 pair('Bail application' if i in [44,371,528,673,896] else 'Civil Revision' if i in [535,601] else 'Criminal Revision' if i==643 else 'Writ petition',n,q,l,r)
 finish('bail' if i in [44,371,528,673,896] else 'conditional')
start(232)
w=span('Furthermore, the investigation has already been completed','at this stage.')
for n in ['Abdullah','Muhammad Umar Ikraam']:pair('Criminal Misc. 255-B/2022',n,'Seek post-arrest bail',A,'Grant on Rs.50,000 bonds with one surety of like amount to trial court satisfaction. Observations tentative.')
finish('bail')

start(802)
offsets=[[t.index('Ghulam Abbas petitioner was tried'),t.index('Bound by a common thread')]]+offsets[1:3]
f='\n'.join(t[l:r].strip() for l,r in offsets)
w=span('It is a broad daylight affair','dealt with leniency.')
pair('Criminal Petition 9-Q/2021','Ghulam Abbas','Challenge conviction and sentence under section 302(b)',Deny,'Decline leave and maintain life sentence and compensation.')
pair('Criminal Petition 12/2021','Naqeebullah','Challenge section 201 conviction and sentence','Partly allowed','Convert petition to appeal. Reduce rigorous imprisonment from five years to three inclusive of pretrial detention. Convert Rs.50,000 fine to compensation payable to deceased’s legal heirs. Six months simple imprisonment in default.',reason='Assistance to the injured victim mitigates punishment but does not excuse withholding evidence.')
finish('mixed')
start(700)
w='The transfer order cannot be struck down on basis of wedlock policy.'
pair('WP 1854/2016','Muhammad Ismail','Challenge transfer from Islamabad to Quetta',Deny,'Maintain transfer.')
pair('WP 2389/2016','Muhammad Ismail','Challenge termination by withdrawal of reinstatement',A,'Set aside notification dated 16.05.2016. Respondent No.1 may withdraw reinstatement or take appropriate action after hearing petitioner.',reason='The notification was issued without first giving the petitioner an opportunity to be heard.')
pair('WP 2975/2016','Prof. Dr. Masood Hameed Khan','Challenge changes affecting PM&DC presidency',Deny,'Leave existing Council actions intact. No restoration to membership or presidency.',reason=span('In this regard, last substitution','part of 1962 Ordinance.'))
finish('mixed')
for i,n,q,r,s,h,affected in [
(143,'Ali Murad Siddiqui','Challenge FIA notice of 3.10.2023 for willful default','Set aside notice. Bank may file fresh complaint against petitioner and respondent No.6 only subject to statutory requirements.','the question of whether the customer defaulted','can be pursued.','Ali Murad Siddiqui and respondent No.6'),
(145,'Syed Muhammad Ali','Obtain relief for plot 160, Shah Jamal Scheme','Verify claimant and heirs of Naseem Mumtaz. Allot equivalent alternative plot of same value, description and size (04 kanal 24 sq.ft.) or pay current market compensation forthwith.','From the above case law and provision of Article 24','Shah Jamal Scheme, Lahore.','Petitioner and other verified legal heirs of Naseem Mumtaz'),
(167,'Secretary, Ministry of Housing and Works and others','Reverse decree of 23.09.2021 directing apartment handover','Dismiss respondents’ suit without costs. Respondents may take possession on paying Rs.8,84,000 additional cost and any outstanding dues and meeting all brochure obligations. Delay compensation denial remains unchallenged.','By signing the application forms','liable to be revised.','Respondent allottees'),
(380,'Ehsan Ullah Chaudhry','Challenge Magistrate order of 30.06.2022 on cancellation report','Set aside order. Agency may file fresh cancellation report in accordance with law. If received, Magistrate must hear all stakeholders and issue a reasoned order.','Consequently, a Magistrate when receives','well-reasoned order.',None),
(467,'Khalid Anwar and others','Challenge freezing of bank accounts','Declare restrictions unlawful. NCCIA and banks to unfreeze forthwith. Future coercive action requires express statutory authority, prescribed procedure and applicable notice, hearing, proportionality and judicial safeguards. No costs.','Such collective treatment of relatives','individualized responsibility.',None)]:
 start(i)
 w=span(s,h)
 pair('RFA 629/2021' if i==167 else 'Writ petition',n,q,A,r,affected)
 finish('conditional')

start(8)
offsets[-1]=[offsets[-1][0],t.index('Rs.20-lac per acre (severed land)')+len('Rs.20-lac per acre (severed land)')]
f='\n'.join(t[l:r].strip() for l,r in offsets)
w=span('Furthermore, the respondents themselves admitted','lacking any credible market evidence.')
for p,n in [('54593','National Highway Authority'),('57639','Provincial Government through Land Acquisition Collector')]:
 pair('RFA '+p+'/2023',n,'Challenge compensation decree of 02.05.2023','Partly allowed','Modify rates per acre to Rs.17,00,000 off-road, Rs.17,50,000 link road and Rs.17,00,000 severed land. Add 15% compulsory acquisition charges and 8% compound interest from possession until adjusted compensation is paid. Reject other damages and ancillary claims including litigation costs.','Respondents 1 and 2')
finish('partial')
start(150)
offsets=[[t.index('The husband of the petitioner'),t.index('Hence, this petition.')+len('Hence, this petition.')]]
f=t[slice(*offsets[0])].strip()
w=span('It appears that after giving up all hopes','date of lodging of the FIR.')
pair('Civil petition','Parveen Shoukat','Revise family pension rate using expiry of seven years after disappearance','Partly allowed','Convert to appeal. Set aside judgment and recalculate using 14.01.2000 as probable date of death. Complete revision within two months of judgment.')
finish('partial')
start(261)
offsets=offsets+[[t.index('On searching shopper,'),t.index('Two sealed parcels were prepared.')+len('Two sealed parcels were prepared.')]]
f='\n'.join(t[l:r].strip() for l,r in offsets)
w=span('We are constrained to hold, in the circumstances','Agency, Lahore.')
pair('Criminal Appeal 1089/2018','Ansar Abbas alias Pakori','Challenge narcotics conviction and sentence','Partly allowed','Substitute section 9(b) for 9(c). Impose one year and three months rigorous imprisonment and Rs.9,000 fine with fifteen days simple imprisonment in default. Preserve trial directions on case property. Return record immediately.')
finish('partial')
start(432)
w=span('In addition to the parties’ names','could not have been safely relied upon.')
pair('WP 3918/2021','Abdul Jabbar','Challenge award of gold, past maintenance, delivery expenses and dowry and seek reduction of child maintenance','Partly allowed','Set aside only gold ornaments award. Maintain remaining decrees including maintenance without reduction.','Mst. Saba Kausar and respondent No.2')
finish('partial')
start(548)
offsets=[[t.index('Mst. Nazia Anwar appellant'),t.index('Hence, the present appeal')]]
f=t[slice(*offsets[0])].strip()
w=span('although it is proved beyond doubt','inherent obscurities ingrained therein.')
pair('Criminal Appeal 206/2016','Mst. Nazia Anwar','Challenge section 302(b) conviction and death sentence','Partly allowed','Maintain conviction. Reduce death sentence to life imprisonment with section 382-B credit. Maintain compensation to heirs and default imprisonment.')
finish('partial')

out=base/'structured_v4_conditional'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
def counts(rs):
 return dict(collections.Counter(d['verdict'] for r in rs for d in json.loads(r['messages'][2]['content'])['decisions']))
assert rows[:305]==read(old/'simulation_train.jsonl')
assert len(seen)==len(rows)==305+len(audit)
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
save('conditional_audit.jsonl',audit)
report=dict(training_cases=len(rows),new_cases=len(audit),categories=dict(collections.Counter(e['kind'] for e in audit)),combined=counts(rows),added=counts(rows[305:]),empty_citations=sum(not e['citations'] for e in audit),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 conditional remedies
Use simulation_train.jsonl alone. The first 305 rows reproduce the relief edition. Do not append the prior corpus again. The audit is evidence for review and contains answers.
The mixed category requires different verdicts within a judgment. Bail and other conditional outcomes are counted separately from mixed cases. Partial includes a sentence reduction with a default term. The current proceeding controls the verdict, even when the underlying suit was only partly granted. Dismissed includes a negative answer to a death confirmation reference. An application to cancel bail does not itself cancel bail.
Zero-based audit offsets refer to local cleaned judgment full_text. Null reason offsets indicate summaries supported by the judgment rather than verbatim quotations. The operative text and preceding context are retained separately. Requests use caption or procedural roles. For ICA 382 and 383 the cross-appeal spellings Mansur Ahsan and Sohail Najeeb are used. In the PM&DC case the remedy uses the operative notification date 16.05.2016. The earlier narrative refers to withdrawal on 27.05.2016. For the two Asif Ali Zardari medical orders only WP 4187 was included to avoid near duplication.
Citation strings are selected mentions from the source opinions. The relevance field describes the issue. No independent reporter validation or external retrieval was performed. These inputs can reveal authorities unavailable at prediction time. Assess with independent retrieval. Counts describe dataset composition only.
Rebuild from repository root with scripts/judgesim_pilot/conditional_v4.py using the original ledger, local corpus and relief edition.
""")
art=Path('judge-simulation/artifacts')
target=art/'JudgeSim-V4-Conditional.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Relief.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'conditional_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==rows
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
print(report)
