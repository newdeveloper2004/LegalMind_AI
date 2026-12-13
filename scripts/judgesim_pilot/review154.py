import json, re, collections, gzip,hashlib,zipfile
from pathlib import Path
base=Path('output/finetune/judgesim')
v=base/'structured_v4'
def read(p):return list(map(json.loads,p.open('rb')))
L={x['judgment_id']:x for x in read(v/'source_ledger.jsonl')}
def complete(x):
 d=x['draft'];return bool(x['reason_candidate'] and all(d[a] for a in ('request_passages','formal_clauses','action_passages')) and (d['unassigned_authorities'] or d['analogies']))
K=[k for k,x in L.items() if complete(x)]
p=base/'structured_v4_review'
A=read(p/'pending.jsonl')
B=read(base/'structured_v4_expanded/pending.jsonl');R={i:r for i,r in enumerate(A) if r['judgment_id'] in {e['judgment_id'] for e in B}}
P=[i for i,r in R.items() if any(c['verdict'] in ('Dismissed','Partly allowed') for c in r['clauses'])]
corpus=Path('output/court_judgments/cleaned_judgments.jsonl.gz')
D={d['judgment_id']:d['full_text'] for d in map(json.loads,gzip.open(corpus)) if d['judgment_id'] in L}
def get(i):
 k=R[i]['judgment_id'];x=L[k];t=D[k];a=x['order_offsets'][0];return k,x,t,a

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus)==m['corpus_sha256']
for n,h in m['held_out_sha256'].items():assert sha(base/n)==h
tr,va,te=[{r['judgment_id'] for r in read(base/(n+'_meta.jsonl'))} for n in ('train','val','test')]
assert L.keys()<=tr and not(tr&va or tr&te or va&te) and (len(va),len(te))==(273,284)
assert len(R)==192 and sha(p/'pending.jsonl')=='9cf0bc2eba7a2f3e11ff2963744ac90421c0284b463251eebab2c78af7261839'
orig=base/'structured_v4_priority'
pending={e['index']:e for e in read(orig/'pending.jsonl')}
assert len(pending)==154
R={i:R[i] for i in pending}
assert all(r['judgment_id']==pending[i]['judgment_id'] for i,r in R.items())
notes="""1|Province of the Punjab|Syed Danish Hussain Shah|Reverse writ relief concerning eligibility for Assistant Superintendent Jail|Mandatory recruitment criteria|Vacate the Single Judge's order and dismiss the applicant's writ.
13|Director (I&I) (Inland Revenue), Islamabad|Chaudhary Riaz Ahmed and 04 others|Challenge early acquittal in the tax prosecution|Interference with premature acquittal|Vacate acquittal. Special trial court must frame charge, take evidence and finish within six months with compliance report. Parties to appear on 28.11.2022. Fresh section 265-K motion remains available. Delay by appellant may attract sanctions.
18|Govt. of the Punjab|Syed Muhammad Saleem Shah|Challenge judicial intervention in promotion assessment|Review of eligibility versus fitness|Set aside the Single Bench order of 27.2.2019. Fitness remains for departmental assessment.
19|United Bank Ltd.|Muhammad Amjad Hayat Khan|Resist execution of the cost-of-funds award|Jurisdictional limits in execution|Vacate the impugned order and preclude execution of the decree only for cost of funds.
26|Syed Raza Mehdi Baqari|self|Challenge proceedings following retirement and seek benefits|Disciplinary proceedings and retirement|Set aside the orders and release all retirement benefits.
30|Maryam|self|Seek PMAP appointment as Junior Commercial Assistant / Booking|Accrued appointment claims under prior policy|Direct issuance of BS-5 appointment at Lahore Division subject to fitness and departmental requirements. Expedite and complete within thirty days of certified receipt.
32|Kainat Masood|self|Post-arrest bail in FIR 296/2024|Detention must not become punishment|Release on solvent surety of Rs.500,000 with two local reliable sureties of means and matching personal recognizance bond satisfactory to trial court. No prejudice to trial.
34|Taimoor Amir|self|Post-arrest bail in FIR 920|Bail and evidentiary risk|Grant bond of Rs.100,000 with one matching surety, cash permitted subject to trial court satisfaction. Reserve section 406 and guilt for independent trial assessment.
38|Muhammad Bilal Sheikh|self|Obtain bail after arrest in NAB investigation|Liberty pending delayed trial|Grant bail on ten million rupees with one matching surety satisfactory to Deputy Registrar (Judicial). Surrender passport to that officer.
44|Muhammad Ali Asghar|self|Challenge supersession for promotion|Right to fair consideration|Vacate supersession letter. Reconsider objectively from supersession date within two months or next DSB meeting, whichever comes first. No automatic promotion.
54|Government Punjab|Zia Akram|Reverse writ interference with recruitment|Judicial restraint in departmental assessment|Set aside order of 08.10.2024 and dismiss the respondent's writ without costs.
91|Ali Shahzad alias Shan Ali|self|Post-arrest bail for delay|Delay and expeditious trial|Grant bail on Rs.100,000 with one equivalent surety to trial court satisfaction. Observations tentative.
99|Kafayat Ullah|Muhammad Umar|Cancel pre-arrest bail granted to respondent 4|Review of pre-arrest protection|Vacate the grant only as to respondent 4 and cancel his pre-arrest bail.
102|Punjab Group of Colleges|self|Challenge judgment upholding fee notifications|Subordinate rules and statutory authority|Set aside judgment and declare notifications unlawful. No refund of fees already paid under the undertaking.
132|Anam Bibi|self|Challenge rejection from PPSC recruitment|Enforceability of public recruitment rules|Set aside rejection and related orders. Include petitioner in remaining recruitment stages under applicable rules.
136|National Transmission and Dispatch Company|respondent No.3|Challenge Ombudsman and presidential orders on a service grievance|Exclusion of personal service grievances|Declare both orders void from inception for excess of jurisdiction and set them aside.
142|Khurshid|self|Challenge removal from service|Absence and disciplinary action|Set aside removal orders. Authority may conduct a regular inquiry.
145|Mst. S. Yasmin|self|Claim late husband's service benefits|Maintainability of widow's service benefit claim|Set aside posthumous dismissal. Pay widow all service benefits within one month of certified receipt.
158|Allah Ditta|self|Challenge disciplinary proceedings|Duty to exercise statutory authority reasonably|Vacate both orders. Hold and conclude fresh inquiry after proper hearing for all concerned.
163|Nadeem Ikram|self|Challenge full diyat security condition on pre-arrest bail|Proportionality of bail conditions|Replace full diyat security and automatic vacation with bail bonds or cash surety of Rs.50,000 and one matching surety satisfactory to trial court.
165|Dr. Uzma Hamid Siddiqui|self|Obtain revised police record certificate|Criminal history disclosure|Issue revised certificate omitting FIR 570/2016 within ten days of certified receipt. Preserve internal records and mandatory statutory or judicial disclosure. No costs.
172|Liaqat Ali Khan etc.|self|Challenge settlement order and seek direct sale of state land|Equitable relief and unclean hands|Uphold public auction with first refusal. Send judgment to Senior Member, Board of Revenue for recovery of possession and Tawan from petitioners for illegal occupation until recovery. Report through Deputy Registrar (Judicial) within two months.
174|Najeeb Mehmood|self|Restore suit dismissed for nonprosecution|Limits on disposal when only an application is listed|Vacate both refusals and dismissal. Restore suit at stage fixed for 29.09.2015. Each side bears own costs.
181|Muhammad Iqbal|self|Challenge rejection of nomination|Absence of proposer or seconder|Vacate the order and direct Returning Officer to include appellant among eligible candidates.
189|Naseer Ahmad Nasir|self|Challenge civil detention for execution|Required inquiry before detention|Vacate committal. Release immediately on appearance surety pending executing court inquiry under Order XXI Rule 40 and section 51. Permit evidence and require a reasoned decision.
197|Faysal Bank Limited|self|Reverse dismissal of recovery suit for nonprosecution|Dismissal when suit not fixed for hearing|Restore suit to Banking Court for hearing of all concerned and reasoned judgment within sixty days of certified receipt.
204|Hussain Lawai|self|Post-arrest bail in reference 13/2019|Bail in accountability proceedings|Grant bail on Rs.10,00,000 with one matching surety satisfactory to trial court.
49|Mst. Tahira Parveen|minor and Muhammad Aslam|Challenge appellate guardianship award|Custody and maternal remarriage|Vacate appellate judgment and restore dismissal of the father's guardianship petition.
62|Mazhar Gilani|self|Challenge refusal of proforma promotion consideration|Procedural mistake and access to merits|Vacate both letters and require lawful consideration of proforma promotion without directing its grant.
68|Tufail Ahmad|self|Post-arrest bail in FIR 29/2021|Judicial scrutiny before curtailing liberty|Grant bail on Rs.500,000 with two matching sureties to trial court satisfaction. No prejudice to trial.
95|Saeed Ahmad Saeedi|self|Challenge denial of section 265-K acquittal|Limits of DNA evidence|Set aside the refusal and acquit after the complainant resiled and no probability of conviction remained.
107|Haji Raja Mubarak Hussain|Masood Alam|Reverse appellate remand in specific performance suit|Effect of evasive denial|Vacate appellate remand and restore civil court judgment of 12.11.2014 without costs.
113|Nosheeba Nazeer|Ali Raza|Seek custody of minor|Interim custody and welfare|Hand child to mother. If father applies under section 25 decide independently, preferably within two months of filing. Mother must produce child for visits when directed and father may not remove child from court premises.
116|Mudassar Riaz|self|Review cognizance of section 193 offence|Lawful authority required for coercive action|Set aside the order of 08.07.2024.
125|Bashir Ahmad|self|Challenge recall of prosecution witness PW-1|Unfavourable testimony versus hostility|Set aside trial court order of 09.05.2019 allowing recall.
126|M/s Madina Steel Mills|self|Challenge discriminatory tax treatment|Equal treatment of comparable entities|Vacate Commissioner order and direct parity with Ali Steel Re-Rolling Mills.
151|S.M. Iqtidar-ul-Hassan Bukhari|self|Seek expunction of ACR remarks|Communication of adverse service remarks|Expunge disputed annual confidential report remarks.
155|Muhammad Gulfam Shafi|self|Challenge orders in summary trial|Fair hearing in summary trials|Set aside both orders and acquit. Circulate trial guidance to judicial and executive magistrates.
159|International Islamic University|respondent No.4|Challenge Ombudsman jurisdiction over employee pension contribution|Personal service grievance bar|Vacate Ombudsman and presidential orders. Preserve respondent 4's right to pursue pension contributions for the disputed period before a competent forum.
180|Muhammad Afzaal|self|Challenge conviction and sentence|Evidence not put to accused under section 342|Set aside conviction and sentence, acquit and release immediately unless required in another case.
186|Bakhat Gull|self|Post-arrest bail in FIR 311|Benefit of doubt at bail stage|Grant bail on Rs.200,000 with one matching surety. Cash permitted to trial court satisfaction. Findings remain tentative.
188|Umme-Kalsoom|Aqeel Haider|Cancel preventive detention|Repeated proceedings on same charge|Set aside detention order and release Aqeel Haider immediately unless otherwise required.
199|M/s JK Sugar Mills (Pvt.) Limited|self|Challenge notices demanding documents|Reasoned exercise of statutory discretion|Set aside both notices dated 03.03.2017 and 06.03.2017.
201|Sajid Sohail|self|Appeal narcotics conviction|Investigation and reliability of prosecution evidence|Vacate trial judgment, acquit in FIR 143 and release unless otherwise required.
208|Rao Humayun Waqas|self|Challenge conviction and sentence|Benefit of reasonable doubt|Set aside conviction and sentence. Acquit and release unless otherwise required. Dispose of case property according to law and return trial record immediately.
11|Muhammad Abbas|self|Challenge conviction and sentence|-|Acquit and release immediately unless otherwise required.
16|Muhammad Sajid|self|Challenge narcotics conviction|-|Vacate conviction and sentence, acquit and release unless otherwise required.
22|Nadeem Arshad|self|Challenge narcotics conviction|-|Set aside conviction, acquit and release unless otherwise required.
67|Haq Nawaz|self|Challenge narcotics conviction and sentence|-|Vacate conviction and sentence, acquit and release unless otherwise required.
85|Muhammad Iqbal Nasir|self|Obtain copy of prosecution USB recording|-|Set aside refusal and direct trial court to supply copy. Require copies for each accused with police reports and notify prosecution for compliance.
127|Shuja-ul-Haq Malik|self|Challenge narcotics and related convictions|-|Acquit on all charges in FIR 79 and release unless otherwise required.
15|Sirdar Muhammad Umer Khan Khosa|self|Reverse rejection of nomination|Election nomination disputes|Vacate rejection, accept papers and permit participation in remaining election stages.
25|Karam Elahi|self|Challenge denial of BS-16 retirement treatment|Equal treatment in employment|Set aside order of 27.05.2025. Issue BS-16 retirement notification with consequential benefits.
28|Shamona Badshah Qaisarani|self|Challenge electoral disqualification|Avoiding prejudice from court error|Set aside the challenged disqualification judgment.
31|Waris|self|Seek post-arrest bail|Other cases without conviction and further inquiry|Grant bail on Rs.1,00,000 with one matching surety satisfactory to trial court.
40|DECENT BUILDERS AND DEVELOPERS and others|STANDARD CHARTERED BANK|Challenge banking decree|Bank's obligation to supply account data with plaint|Vacate decree and remand to Banking Court for leave to defend and fresh decision after both sides give evidence. Parties to appear 18.07.2019.
50|Arshad Mehmood Akhtar|Barkat Ali|Challenge appellate decree in declaratory suit|Need for consequential relief|Set aside appellate decree and restore trial decree of 15.01.2014.
94|Muhammad Jahangir|self|Post-arrest bail in FIR 84/2024|Further inquiry and pretrial detention|Grant bail on Rs.100,000 with two matching sureties satisfactory to trial court. Trial unaffected.
123|Muhammad Ali|self|Challenge narcotics conviction in FIR 282-2014|Doubt about recovered substance|Vacate conviction, acquit and release immediately unless otherwise required.
144|Shafiq A Shahzad|self|Seek post-arrest bail|Review of public authority jurisdiction|Grant bail on one million rupees with two matching sureties satisfactory to Additional Registrar (Judicial). Reserve civil and criminal merits.
147|Rizwan|self|Challenge conviction in Criminal Appeal 109/2009|Benefit of reasonable doubt|Acquit and release immediately unless required elsewhere.
160|Saeed|self|Challenge conviction and sentence|Benefit of doubt|Acquit and release immediately unless otherwise required.
205|Muhammad Imran|self|Challenge conviction in Criminal Appeal 38/2015|Benefit of reasonable doubt|Acquit and release immediately unless required elsewhere.
214|Afzal Nazir|self|Reverse customs conviction|Adverse inference on withheld evidence|Acquit, discharge bonds and sureties, return articles, passport and US $39100 against receipt and discharge security for articles already returned. Dispose of both ancillary applications.
74|Ambreen Gohar|respondent No.3|Challenge alternate valuation of gold ornaments|Valuation when actual delivery is impossible|Modify only the outstanding gold obligation, excluding the retained maala. Deliver ornaments or pay market value at payment if delivery impossible. Executing court may quantify within decree. Other relief remains intact. No costs.
121|Tabish Badar|self|Challenge ECL placement|Authority to restrict foreign travel|Set aside memorandum and remove listing immediately. Notify FIA and immigration passport authorities and report compliance within seven days.
124|Abdullah Hassan|Zahid Mehmood|Challenge appellate decree concerning donor evidence|Admissibility and cross-examination|Set aside appellate decree and remand for fresh appellate decision without costs.
152|Omer Nazeer|self|Quash FIR 432 under sections 419 and 420|Quashing criminal proceedings|Quash FIR. Preserve recourse to PTA or statutory appeal against its decision.
153|HAMMAD NADVI BARLASS|Muhammad Rizwan Shoukat and Syed Aqeel Bukhari|Reverse refusal of FIR registration|Justice of Peace and cognizable allegations|Set aside refusal. Respondent 2 must register FIR against both proposed accused and record petitioner statement under section 154. No determination of guilt.
162|GUL FARAZ|self|Reverse dismissal with costs and secure pension|Access to judicial remedies|Set aside adverse judgment including costs. Release pension and arrears from due date within thirty days of receipt, notifying court. No costs.
207|Mst. Nusrat Jan|respondents No.1 to 5|Challenge refusal to summon five accused|Fair trial and administration of justice|Set aside both orders. Issue process immediately and expedite trial, preferably within six months. Day-to-day hearings permitted.
212|Naeem-ur-Rehman|respondent No.3|Challenge deputation as Secretary of Workers Welfare Fund|Appointment to statutory office|Invalidate appointment and inconsistent part of Rule 11. Respondent 3 must relinquish charge immediately and report back. Governing Body must appoint promptly in consultation with federal government.
"""
notes={int(s.split('|')[0]):s.split('|')[1:] for s in notes.splitlines()}
rows=read(orig/'simulation_train.jsonl')
assert len(rows)==76
out=base/'structured_v4_review154'
out.mkdir(exist_ok=True)
audit=[];hold=[];nocite=[]
def quote(s,end):
 b=t.index(s);return t[b:t.index(end,b+len(s))+len(end)]
def proof(q):
 b=t.index(q);return dict(start=b,end=b+len(q),quote=q)
def add(scope,party,affected,ask,label,why,remedy,order=None):
 j=len(req)+1
 if affected=='self':affected=party
 common=dict(id=j,proceeding=scope,requester=party,affected=affected)
 req.append(dict(**common,current_request=ask))
 dec.append(dict(**common,verdict=label,reasoning=why,remedy=remedy))
 prooflist.append(dict(id=j,party=proof(party),reason=proof(why),order=proof(order or o)))
 assert why not in f and (order or o) not in f,k
def cite(c,topic):
 refs.append(dict(citation=c,relevance=topic));proof(c)
def between(p,q):return quote(p,q)
Deny='Dismissed';Allow='Allowed';part='Partly allowed';disp='Disposed with directions'
for i,r in R.items():
 k,x,t,a=get(i);f=x['facts'];o=x['court_order'];w=r['reason']['quote']
 assert hashlib.sha256(t.encode()).hexdigest()==x['source_sha256'] and t[slice(*x['order_offsets'])].strip()==o and w in t[:a]
 assert f=='\n'.join(t[b:e] for b,e in x['facts_offsets'])
 for c in r['citations']:assert t[slice(*c['offsets'])]==c['citation']
 req=[];dec=[];refs=[];prooflist=[];note=''

 if i in notes:
  who,affected,ask,topic,effect=notes[i]
  authority=r['citations'][-1]['citation'] if r['citations'] else None
  if i==11:w=quote('So in the light of supra discussion','not suicide.')
  if i==16:w=quote('the facts of the present case create doubt','not to the prosecution.')
  if i==67:w='The prosecution has failed to prove its case beyond reasonable doubt.'
  if i==85:w=quote('in order to enable the accused to exactly','-:8:necessary.')
  if i==68:w=quote('Trial of the petitioner / accused has not','any purpose.')
  if i==126:w=quote('The respondent-CIR have failed','amounted to arbitrariness.')
  if i==155:o=o.split('Before parting')[0].strip()
  if i==74:authority='2013 SCMR 1049'
  if i==121:
   authority='PLD 2016 SC 808'
   w=quote('A person whose fundamental rights','then justiciable.')
  if i==153:w=quote('Nevertheless, they entered into an agreement','Section 154 Cr.P.C.')
  if i==162:w=quote('In this perspective, and keeping in view','vested and enforceable.')
  if i==207:w=quote('this Court is of the opinion that in the present case not only','issue process against respondents No.1 to 5')
  if i==212:w=quote('Further the legislature in Section 8','competent authority to appoint Secretary WWF.')
  if i==15:w=quote('Petitioner has seriously disputed','inclined to dilate upon.')
  if i==25:w=quote('The respondents have not been able to differentiate','retire in BPS-16.')
  if i==31:w='The investigation of this case is complete and his person is no more required to the police for further investigation.'
  if i==40:w=quote('we are of the opinion that filing of subsequent','made by the Appellants.')
  if i==147:w='On the other hand, there are cogent reasons to doubt that the eye-witnesses were present on the spot and seen the occurrence.'
  if i==160:w=quote('So, after considering all the pros','any shadow of doubt,')
  if i==205:w='In view of above, this court is of the firm opinion that the prosecution remained fail to prove its case against the appellant beyond any shadow of reasonable doubt.'
  if i==214:authority='2006 SCMR 1846'
  if i==99:
   authority='2021 S C M R 518'
   w=quote('While passing the impugned order dated 14.06.2021','narrated by the prosecution witnesses.')
  if i==136:w=quote('Article 9(2), however, bars','has been working.')
  if i==163:w=quote('This Court, thus finds that while','Section 498 Cr.P.C.')
  if i==165:w=quote('However, the Petitioner remains entitled','in an acquittal.')
  if i==174:w=quote('it emerges that suit was at','decision upon application for temporary injunction.')
  if i==189:w=quote('The learned Executing Court has committed','prescribed by the statute.')
  if i==91:w=quote('The mere presence of prosecution witnesses in Court','statutory right.')
  if i==204:o=o.split('\n')[0]
  if authority: cite(authority,topic)
  add(re.sub(r'^(?:this |instant )','',r['clauses'][0]['scope'],flags=re.I),who,affected,ask,Deny if i==172 else Allow,w,effect)
 if i==96:
  cite('1992 SCMR 687','Reframing questions in a tax reference')
  reason=quote('In the present case, the Appellate Tribunal','to the said extent.')
  for n in ['169','168']:
   add('ITR '+n+'/2025','Commissioner Inland Revenue','M/s D. H. Fertilizer Ltd.','Review treatment of sales promotion and marketing expenditure.',disp,reason,'No detailed consideration and no reasoned order. Remand only classification as capital or revenue to Appellate Tribunal for reasons and consideration of cited cases, preferably within 60 days of certified receipt. Send sealed copy.')
 if i==101:
  cite('2016 SCMR 1254','Police unity and separate seniority lists')
  for n,who in [(909,'Khalilullah Kakar'),(910,'Irfan Ali'),(911,'Khalilullah Kakar'),(912,'Abdul Haleem and another')]:
   add('CA '+str(n)+'/2020',who,'Provincial Police Officer, Balochistan','Challenge direction for joint police seniority list.',Allow,quote('So far as the law laid down by this Court in Gul Hassan','one indivisible body’.'),'Set aside High Court judgment requiring joint list. Separate lists through DSP may stand.',o.split('\n')[0])
  add('Criminal Original Petition 87/2020','Irfan Ali','Provincial Police Officer, Balochistan','Initiate contempt proceedings.','Disposed as infructuous','Since, the main appeals have been allowed','Close contempt matter as infructuous without adjudicating liability.',o.split('\n')[2])
 if i==140:
  cite('PLD 1995 SC 423','Statutory basis of subordinate regulations')
  f=quote('Through this judgment, I propose to decide writ petitions No.541','absence of service rules, are illegal.')
  reason=quote('In these circumstances, I am of the view that the petitioners acquiesced','framing of the 2015 Regulations.')
  for num,name,ask in [('541','Dr. Abdur Rashid','Challenge promotion board and 2015 regulations.'),('558','eight petitioners','Challenge composition and regulations and seek promotion by original seniority.'),('634','three petitioners','Challenge service regulations and absorption without rules and seek prior seniority.')]:
   add('WP '+num+'/2020',name,'DRAP and federal government',ask,disp,reason,'No reversal of service options. Promotion board stands. Within two months of announcement the federal government must prescribe director requirements on Policy Board recommendations and DRAP must obtain approval and prescribe service and recruitment rules. No costs.')
 if i==10:
  cite('PLD 2010 Supreme Court 1021','Prison remission powers')
  f=quote('CPLA No.287-P of 2016','111-P of 2019')+'\n'+quote('Through their petitions, the Petitioners have assailed','punishments which they were awarded were remitted.')
  for num in [287,290,291,292,293,294,295,310,110,111]:
   moot=num in (111,290,292,295)
   reason=quote('It has been brought to our notice that the convicts','respective sentences.') if moot else quote('Even otherwise, the notifications issued','benefit of remissions.') if num in (291,293) else quote('The denial of remissions even','Article 25.')
   add('CPLA '+str(num)+'-P/'+('2016' if num==287 else '2019'),'Government of KP','respondent in this petition','Challenge the High Court remission ruling.',Deny if moot else Allow,reason,'Dismiss as infructuous after release on completion of sentence. No merits determination.' if moot else 'Convert to appeal, allow and set aside the corresponding High Court judgment.',quote('As such, the said Cvi','infructuous.') if moot else o.split('\n')[0])
  note='Caption includes 290-P omitted by opening paragraph. General allowance allocated by excluding four expressly moot petitions. Verify docket assignment against scan before training.'

 if i in [69,149]:
  cite(r['citations'][-1]['citation'],'Further inquiry before trial and conditional release')
  people,amount,scope=(['Muhammad Akhtar','Muhammad Ansar'],'1,00,000','FIR 12/26') if i==69 else (['Muhammad Zakariya','Muhammad Akram'],'10,00,000','FIR 955')
  for name in people:add(scope,name,'self','Post-arrest bail.',Allow,w,'Grant bail on Rs.'+amount+' with two matching sureties for this petitioner to trial court satisfaction. No prejudice to trial.')
 e=dict(review_note=note,index=i,judgment_id=k,source=x['source_url'],sha256=x['source_sha256'],original_clauses=r['clauses'],evidence=prooflist,authority_evidence=[proof(c['citation']) for c in refs])
 if req:
  assert len(req)==len(dec)==len(prooflist)
  user=dict(facts=f,requests=req,precedents=refs,analogies=[])
  answer=dict(decisions=dec,authorities_in_judgment=[c['citation'] for c in refs])
  target=rows if refs and i!=10 else nocite
  target.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=json.dumps(user,ensure_ascii=False)),dict(role='assistant',content=json.dumps(answer,ensure_ascii=False))]))
  e.update(file='simulation_train' if refs and i!=10 else 'supplement',line=len(target),input_evidence=[proof(f)] if f in t else [proof(s) for s in f.split('\n')] if i==10 else x['facts_excerpt_offsets'] if 'facts_excerpt_offsets' in x else x['facts_offsets'])
 else:
  e.update(note=note or 'Pending individual interpretation',prior_flags=r['flags'],reason_candidate=w,order=o)
  hold.append(e)
 audit.append(e)
def write(n,a):
 (out/(n+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in a),encoding='utf8')
for n,l in [('simulation_train',rows),('supplement',nocite),('audit154',audit),('pending',hold)]:
 write(n,l);print(n,len(l),collections.Counter(d['verdict'] for row in l if 'messages' in row for d in json.loads(row['messages'][2]['content'])['decisions']))

assert len(audit)==len({e['judgment_id'] for e in audit})==154
assert len(hold)+len(nocite)+len(rows)-76==154
for entry in audit:
 if 'line' not in entry:continue
 row=(rows if entry['file']=='simulation_train' else nocite)[entry['line']-1]
 u,d=[json.loads(msg['content']) for msg in row['messages'][1:]]
 assert [z['citation'] for z in u['precedents']]==d['authorities_in_judgment']
 for q,y,e in zip(u['requests'],d['decisions'],entry['evidence'],strict=True):
  assert q['id']==y['id']==e['id'] and all(q[n]==y[n] for n in ('requester','affected','proceeding'))
  for name in ['order','reason','party']:
   z=e[name];assert D[entry['judgment_id']][z['start']:z['end']]==z['quote']

issues="""0|Identify relief incorporated by reference in truncated closing.
2|Map both petitioners and effect of vacating both criminal orders.
3|Match individual quarters and civil applications to remand.
4|Replace quoted probation rule with specific penalty finding.
5|Identify additional revision applicants and distinguish injunction from possession.
6|Pre-arrest request conflicts with post-arrest grant.
12|Verify corrupted order date and missing precedent.
17|Map service appeals to individual promotion claims.
24|Assign each section 265-K applicant to connected proceeding.
29|Result notification appears later than challenged dismissal. Check chronology.
37|Verify adjournment history and which party requested time.
39|Truncated High Court order date and two appeals.
42|Match four pending ROR numbers to individual petitioners.
45|Determine separate disposal of CR 840/2011.
47|Last cited authority was invoked to defend FIR. Verify treatment.
51|Incomplete dates for three judgments. No cited passage.
59|Identify each party affected by reversal of concurrent decrees.
60|Determine whether cost-of-funds authority is distinguished.
61|Confirm documentary conditions for export rebate and security.
63|Identify other petitioners and autonomy of employing body.
65|Separate execution remedy from registrar directions and prospective effect.
66|Identify every transferred prisoner and conditional sentence adaptation.
70|Confirm each appellant’s interest in allotment.
73|Allocate bank refunds to the respective account holders.
78|Check OCR of case number and each surety obligation.
81|Replace generic reference to circumstances with precise evidence ruling.
82|Resolve additional parties and competent alternative authorities.
83|Identify both appeals and all suits transferred under paragraph 5.
84|Separate restoration of voter list from future PCB directions.
88|Check all applicants and surviving proceedings.
100|Specify consideration for dissolution restored by family decree.
106|Identify purchasers bound by restored section 12(2) refusal.
109|Separate new section 62 direction from contingent section 63 process.
110|Match each service appeal to affected employee.
111|Verify which earlier decree revives across connected appeals.
114|Match employee groups to classification finding.
118|Second superseded petitioner not identified by caption.
122|Map underlying revenue orders to each affected party.
128|Match objections reinstated under paragraph 43 to appeals.
129|Post-arrest opening conflicts with remand for two pre-arrest applications. Dismissal is hypothetical.
130|Check substitution of heirs after deaths of respondents.
131|General detention rationale insufficient for case-specific anticipatory relief.
134|Quoted petitioners in plural despite individual ECL request.
141|Identify forum election and surviving remedy.
143|Alternative punishment question expressly left open. Find actual bail basis.
146|Map proposed advocates and original parties separately.
148|Reason extracted addresses timeliness rather than defective service.
150|Separate charge hearing from previous bail and continuing trial.
154|Confirm inquiry order limited to petitioner.
157|Verify proprietary grant and affected recipients.
161|Identify actual dismissal consequences versus drafting discussion.
164|Replace generic justice language with municipal order defect.
166|Distinguish both writ petitions from rejected underlying revision.
167|Reporter citation interrupted by page header.
168|Identify both appellants and precise foreign judgment exception.
170|Restore committee modification incorporated by reference. No precedent.
171|Verify relation of criminal orders to pending sale deed litigation.
175|Confirm transfer rule and relevance of constitutional authority.
176|Recover possession obligations incorporated from agreement.
179|Order references appellant 1 while opening identifies appellants 2 and 3.
182|Map multiple consumer claims to individual damages and expenses.
183|Verify relevance of election qualification authority to bail.
184|Identify legal heirs and parties to mutation dispute.
185|Identify prohibited family court measure and actual statutory ground.
190|Separate staff groups and unresolved executive salary decision.
191|Confirm acquisition finality authority and affected parcels.
192|Identify original writ parties and renewed hearing obligations.
195|Check all parties to restored ex parte relief.
198|Identify specific further inquiry grounds and bond terms.
200|Last citation expressly signals a different view.
202|Identify every appellant and leave application returned to chambers.
203|Verify effect of earlier execution ruling on restored trial order.
206|Separate maintenance needs for each child.
210|Identify proper forum and affected claimant.
211|Resolve section 539-A application versus 539-B inspection reasoning.
213|Identify all substituted heirs and effect on proposed joinder."""
issues={int(s.split('|')[0]):s.split('|')[1] for s in issues.splitlines()}
assert issues.keys()=={e['index'] for e in hold}
for e in hold:e['note']=issues[e['index']]
write('pending',hold);write('audit154',audit)
assert rows[:76]==read(orig/'simulation_train.jsonl')
for e in audit:
 if 'line' in e:
  t=D[e['judgment_id']]
  for z in e['authority_evidence']:assert t[z['start']:z['end']]==z['quote']
def counts(arr):return collections.Counter(d['verdict'] for r in arr for d in json.loads(r['messages'][2]['content'])['decisions'])
(out/'manifest.json').write_text(json.dumps(dict(prior=counts(rows[:76]),added=counts(rows[76:]),combined=counts(rows),held_out_sha256=m['held_out_sha256'],pending=len(hold),supplement=len(nocite),files={n:sha(out/n) for n in ['simulation_train.jsonl','audit154.jsonl','pending.jsonl','supplement.jsonl']}),indent=2))
(out/'README.md').write_text("""Structured V4 review of 154 remaining records

simulation_train.jsonl is a candidate set for research review. The first 76 lines are unchanged. New lines 77-147 correspond to audit154.jsonl entries with file simulation_train. Each line represents one judgment and can have multiple decisions. Join by file and one-based line. Earlier mappings are in history. Original clauses are extraction candidates, not verified labels.
Supplement line 1 is quarantined. The remission caption and opening disagree about 290-P. The four explicit moot exceptions are distinguished from general relief. Remaining lines have no confirmed precedent. Do not merge the supplement. Pending rows have individual review notes.
Review used selected passages from cleaned local judgment text with literal checks, not complete PDF rereading or independent confirmation of reporter holdings. Decision summaries and citation relevance are interpretations. Some group proceedings use collective captions or docket identifiers where individuals are not specified. Exact conditions and dates are preserved in source quotes. Historical outcomes are not predictions. Court-selected references are retrospective. A new procedural label Disposed as infructuous records a moot contempt petition and must not count as a merits dismissal.
The main file is heavily skewed toward allowed cases. Do not use its distribution as a natural outcome prior. No training was run. Run scripts/judgesim_pilot/review154.py from the repository with prior outputs and cleaned corpus present.
""",encoding='utf8')
dest=Path('judge-simulation/artifacts/JudgeSim-V4-Review154.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for n in ['simulation_train.jsonl','audit154.jsonl','pending.jsonl','supplement.jsonl','manifest.json','README.md']:z.write(out/n,n)
 z.write(__file__,'review154.py')
 with zipfile.ZipFile(dest.with_name('JudgeSim-V4-Priority.zip')) as old:
  for n in old.namelist():
   if 'audit' in n or n in ['review226.jsonl','README.md']:z.writestr('history/'+n,old.read(n))
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print(counts(rows[76:]))
