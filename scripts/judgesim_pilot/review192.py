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
orig=base/'structured_v4_expanded'
rows=read(orig/'simulation_train.jsonl')
assert len(rows)==41
out=base/'structured_v4_priority'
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
 if i==27:
  cite('PLD 1974 Supreme Court 139','Limits of constitutional intervention in fact finding')
  add('Writ 32-R/2000','Hafiz Muhammad Zaman Khan through his legal heirs','self','Challenge the settlement orders of 09.07.1996 and 06.05.2000.',Deny,w,'Uphold both orders without costs. Transmit the judgment for implementation by the Deputy Commissioner, Multan within three months and reporting to the Deputy Registrar (Judicial).')
 if i==33:
  cite('1993 MLD 590','Justification for adopting an identical mark')
  who='Said Karim';other='Khushi Muhammad through his legal heirs'
  f=quote('Through instant appeal, appellant assailed consolidated','as and when offered for sale.')
  add('RFA 66/2006',who,other,'Reverse the competing injunction decrees.',Deny,quote('In view of the foregoing, the appellant has failed','ADAMJEE”.'),'Affirm the consolidated decree. Each side bears its costs.',quote('whereas the present appeal','is affirmed.'))
  for num,mark in [('283','125009'),('285','104482')]:
   add('FAO '+num+'/2006',who,other,'Reverse refusal to rectify or expunge registration '+mark+'.',Deny,quote('The orders dated 28.06.2006 passed by the Registrar','and rectification.'),'Leave registration '+mark+' intact. Parties bear own costs.','FAO Nos.283 & 285 of 2006 are also dismissed.')
  add('FAO 229/2007',other,who,'Lift the Registrar’s restriction on use of similar labels.',Allow,quote('Likewise, the order dated 25.04.2007','prior user rights.'),'Vacate the Registrar’s restraint of 25.04.2007. Parties bear own costs.',quote('FAO No.229 of 2007 is allowed','set aside;'))
 if i==58:
  cite('2012 SCMR 274','Policy for Rule 29-A allotments, distinct from Rule 12')
  who='Mst. Shazia Shamim Rizvi'
  add('CR 277/2017',who,'self','Reverse rejection of the housing plaint.',Allow,quote('Although, the civil Court has the jurisdiction','rejection of the plaint.'),'Vacate both orders. Remand to civil court for issues and evidence, preferably within two months. Respondent 3 may seek joinder. No adjournments by contesting parties. No costs.',o.split('As regards the challenge')[0].strip())
  add('WP 2019/2017',who,'self','Invalidate the Rule 29-A cancellation policy.',Deny,quote('As regards the challenge thrown','not under Rule 29-A of A.A.R., 2002.'),'Leave the policy intact without costs.','writ petition No.2019/2017 is dismissed.')
 if i==64:
  cite('2011 SCMR 965','First-offender sentencing mitigation')
  add('Criminal Appeal 788/2010','Muhammad Esa','self','Challenge conviction and sentence.',Deny,quote('Consequently, we are inclined to maintain','lenient view.'),'Maintain conviction but reduce rigorous imprisonment to time served, fine to Rs. 20,000 and default simple imprisonment to five months.',o.split('\n')[0])
 if i==75:
  add('CR 1415/2013','Rao Talib Ali Khan','self','Challenge execution and auction of the attached decree.',part,quote('Mere failed attempts','(FSV).'),'Vacate sale and confirmation only. Executing court must notify parties, ascertain forced sale value, set that reserve and reauction. Payment remains optional. No costs.')
  add('CR 1138/2013','Rao Muhammad Rafiq','self','Challenge execution and auction.',Deny,quote('Even the petitioner in C.R.No.1138','attained finality.'),'Reject this challenge on the merits.','Civil Revision No.1138/2013 is meritless and same is dismissed on merits, in wake of the reasoning extended.')
 if i==79:
  cite('PLD 2020 SC 146','Capacity to give testimony and rationality test')
  add('631-B/2021','Mubeen Ahmed','self','Post-arrest bail in FIR 215.',Deny,quote('For the aforesaid reasons, this Court feels','charged with and')[:-4],'Refuse bail without prejudicing trial.')
 if i==90:
  why=quote('the person who records dying declaration','risk of error.')
  add('4-P/2014','Ali Gohar @ Gohar Zaman','self','Reverse conviction based on the dying declaration.',Allow,why,'Set aside judgment and release immediately unless otherwise required.',quote('Criminal Appeal No.4-P/2014 is allowed','any other case;'))
  add('3-P/2014','Somaid','Ali Gohar @ Gohar Zaman','Reverse reduction from death to life imprisonment.',Deny,why,'No enhancement because the conviction falls.','Criminal Appeal 3-P/2014 is dismissed.')
 if i==97:
  cite('2015 SCMR 630','Rational exercise of discretion')
  add('Constitutional petition','Dr. Akbar Anjum','respondent No.6','Challenge the Dean appointment summary and notification.',part,quote('The above mentioned analysis leads','eye of law.'),'Vacate only the notification. Competent authority must proceed lawfully on the summary absent another legal impediment. No direct appointment.')
 if i==104:
  cite('2023 SCMR 831','Assessment of related eyewitnesses')
  add('234893-J/2018','Shahid Ali alias Makhi','self','Challenge conviction and sentence.',Deny,quote('However, I am not satisfied','punishable under section 316 PPC'),'Replace section 302(b) conviction with section 316, ten years rigorous imprisonment and Rs.81,03,955/- diyat payable to the deceased’s legal heirs.',quote('As a result of what has been discussed above, the conviction','his appeal is hereby dismissed.'))
 if i==108:
  cite('PLD 2022 Balochistan 73','Due process after issuance of identity documents')
  for name in ['Abdul Jabbar','Khadija']:
   add('WP 2978/2025','MUHAMMAD SHAREEF MIAN',name+' and family','Seek passports within seven days and ancillary declarations, inquiry and penalties.',part,quote('Once the State has itself issued','due process of law.'),'Process, issue or renew passports subject to formalities within fifteen days of receipt. Report compliance immediately thereafter. No costs or express penalties.')
 if i==133:
  cite('2016 SCMR 274','Circumstantial evidence must form a complete chain')
  add('Criminal Appeal 1802/2011','Misbah-ul-Hassan','self','Reverse conviction and sentence.',Allow,quote('In the instant case, the prosecution has failed to provide','benefit of doubt.'),'Acquit and release immediately unless otherwise required.',o.split('\n')[0])
  add('Criminal Revision 1202/2011','Syed Imran Haider','Misbah-ul-Hassan','Enhance sentence.',Deny,quote('Since Mishah-ul-Hassan','enhancement of his sentence.'),'No sentence remains to enhance after acquittal.','Criminal Revision No. 1202/2011 stands dismissed.')
 if i==169:
  add('WP 20532/2019','Mirza Rauf Ahmed','self','Set aside eviction and appellate orders.',Deny,w,'Leave eviction for expiry of tenancy undisturbed.')
 if i==177:
  cite('2021 SCMR 449','Pre-arrest protection and need for investigation')
  add('FIR 552','Khalid NadeemKiyani','self','Seek pre-arrest bail.',Deny,quote('tentative assessment record indicates','purpose of investigation.'),'Refuse pre-arrest bail and recall interim protection without prejudice to trial.')
 if i==187:
  cite('PLD 2001 SC 128','Dower during subsistence of marriage')
  add('Family writ','Fatima Bibi','self','Challenge appellate relief including refusal of deferred dower.',part,quote('In the present case, nothing has been pointed','death.'),'Restore the Family Court dower finding on issue 3 only. Other appellate findings stand.')
 if i==193:
  cite('2016 YLR 1552','Proof of consideration and execution of a promissory note')
  add('RFA 1829/2023','Tanveer Ahmed','Imtiaz Anwar','Reverse summary recovery decree.',Allow,quote('In these circumstances, evidence produced by respondent','duly executed.'),'Set aside the decree and dismiss the respondent’s recovery suit.')

 if i==36:
  cite('2021 MLD 313','Limits on private claims over common grazing land')
  for n,name in [('56073','Bakhsh'),('56076','Noor Muhammad')]:
   add('WP '+n+'/2020',name,'self','Challenge consolidated Board review and seek rights over Charagah land.',disp,quote('In view of above, the petitioners have no locus','their claim is rejected.'),'Set aside the 2020 review and preserve the 2016 revision order. Reject private allotment, lease or purchase rights.')
 if i==86:
  cite('1995 SCMR 1345','Benefit of reasonable doubt')
  why=quote('The withholding of the crime empty','appellant’s guilt.')
  who='Syed Ali Hussain Shah'
  add('Criminal Appeal 34/2024',who,'self','Challenge conviction and life sentence.',Allow,why,'Acquit and release unless otherwise required.',quote('the Crl. Appeal No.34/2024 is ALLOWED','any other case.'))
  q=quote('For the same reasons, the Crl. Appeal','DISMISSED.')
  add('Criminal Appeal 50/2024','Muhammad Asif','Saif Ullah','Overturn co-accused acquittal.',Deny,why,'Leave acquittal undisturbed.',q)
  add('Criminal Revision 61/2024','Muhammad Asif',who,'Enhance sentence.',Deny,why,'No enhancement after acquittal.',q)
 if i==89:
  cite('2024 SCMR 51','Reasonable doubt is a right of the accused')
  add('Criminal Appeal 59174-J/2019','Muhammad Dilshad','self','Reverse conviction and sentence.',Allow,w,'Acquit on benefit of doubt. Release unless otherwise required.',o.split('\n')[0])
  add('Criminal Revision 59075/2019','Rana Muhammad Iqbal','Muhammad Dilshad','Enhance life sentence to death.',Deny,w,'No enhancement following acquittal.',o.split('\n')[-1])
 if i==105:
  cite('2021 SCMR 736','Reasonable doubt in proof of guilt')
  cite('PLD 2008 SC 298','Abscondence alone does not establish guilt')
  why=quote('For what has been discussed above, I am of the firm opinion','any shadow of doubt.')
  for who in ['Allah Ditta','Basharat']:
   add('Criminal Appeal 82543/2022',who,'self','Reverse conviction and life sentence.',Allow,why,'Acquit and release unless otherwise required. Retain property for absconding co-accused’s trial and return trial record immediately.',o.split('For the above reasons')[0].strip())
  add('Criminal Revision 7417/2023','Shah Jahan','Allah Ditta and Basharat','Enhance both sentences.',Deny,why,'No enhancement after both acquittals.','Criminal Revision No.7417/2023 fails and is dismissed.')
 if i==8:
  cite('1987 MLD 49(1) Karachi','Failure to rebut affidavit seeking leave to defend')
  add('Civil revision','Abdul Sattar','self','Overturn refusal of leave to defend.',Allow,quote('As in the instant case, the respondent','opportunity to the respondent to cross examine the same'),'Vacate refusal. Require surety equal to claim within 30 days of production of certified copy, to trial court satisfaction, then try on merits. No costs.')
 if i==23:
  cite('1995 SCMR 1419','Late production of a witness and procedural fairness')
  add('WP 1572/2022','Usman Saad','self','Challenge refusal to allow witness.',Allow,quote('The aspect of taking the respondents','list of documents.'),'Set aside refusal. Petitioner must produce witness at own cost with cross-examination for respondents. No costs.')
 if i==72:
  cite('PLD 2016 SC 276','Limits on appellate interference with acquittal')
  add('Criminal Appeal 1054/2011','Muhammad Tariq','Fazal Abbas & others','Challenge acquittal.',Allow,w,'Vacate acquittal. Trial court to resume from distribution of copies under section 241-A and conclude expeditiously.')
 if i==76:
  cite('1994 SCMR 975','Date of allotment for proprietary rights')
  add('WP 2758/2016','Ashiq Muhammad','self','Seek proprietary rights and conveyance.',Allow,w,'Respondent 1 must reconsider within 90 days from order. No automatic conveyance.')
 if i==80:
  cite('PLD 2017 SC 733','Bail outside the prohibitory clause')
  add('52-B/2022','Shah Zaman Khan','self','Seek post-arrest bail.',Allow,quote('The principle laid down in the case of Muhammad Tanveer','refusal shall be an exception.'),'Grant conditional bail with one matching surety to trial court satisfaction, without prejudice to trial.')
 if i==137:
  cite('2007 SCMR 621','Limitation cannot be waived')
  add('WP 2889/2020','Fauji Fertilizer Bin Qasim Limited','respondent No.2','Challenge NIRC grievance orders.',Allow,quote('It can safely be concluded that respondent No.2','fulfilled by respondent No.2.'),'Vacate both NIRC orders. Remand to the Member to decide timeliness of grievance notice first and delay condonation only if needed. No costs.')
 if i==156:
  cite('2020 CLC 1029','Electronic documentary evidence')
  add('Writ petition','Mehmood Alam Sher','HEC','Challenge judgment on the agreement.',Allow,quote('The Courts below have not considered','judgments of the lower Court.'),'Vacate and remand to trial court for rewritten decision within two months of order. Assess all evidence including Ex-P/8, breach and effect under sections 51 and 52.')
 if i==196:
  cite('2006 SCMR 1192','Concurrent civil and criminal liability')
  add('Criminal Appeal 455/2023','Zahid Hafeez Alvi','Sardar Tahir Khan Niazi and another','Reverse early acquittal.',Allow,quote('The disputed questions of possession','determination on evidence.'),'Vacate order and remand to trial court at pre-acquittal stage with hearing. No finding of guilt, title or merits of separate complaint.')

 if i==41:
  cite('PLD 2014 SC 506','Terms for payment and forfeiture in agreements to sell')
  add('RFA 163/2018','Muhammad Akram','Liaqat Ali Khan','Overturn specific performance decree.',Allow,quote('The learned Civil Court did not refer','retain the advance payment.'),'Subject to return of the advance, vacate the decree and dismiss the suit. Respondent 1 may withdraw the court deposit. No costs.',o.split('\n')[0])
 if i==57:
  cite('PLD 2020 S.C. 508','Mother’s means and welfare of the minor')
  add('Custody petition','Mst. Robina Iqbal','minor and respondent No.3','Challenge guardianship rulings.',Allow,quote('since the courts below erred in law in not determining','passed the impugned judgments'),'Vacate both judgments and dismiss respondent 3’s guardianship petition. Respondent 3 may apply to the guardian court for a meeting schedule.')
 if i==87:
  cite('2011 CLC 1160','Bias and removal of an arbitrator')
  add('Civil revision','Syed Munir Syed','respondent No.1','Challenge restrictions on arbitration.',Allow,w,'Set aside both orders and dismiss the section 31 application. Named arbitrator expected to proceed expeditiously. No costs.')
 if i==92:
  cite('2013 SCMR 464','Limitation after withdrawal of proceedings')
  add('Civil revision','Raja Arshad Mahmood','Matloob Ellahi Paracha','Challenge rejection of Order VII Rule 11 application.',Allow,w,'Vacate refusal and dismiss the recovery suit including interest as barred.')
 if i==98:
  cite('2024 SCMR 985','Assessment of applications under sections 22-A and 22-B')
  add('WP 4117/2026','Muhammad Mohsin Javed','respondent No.4','Challenge Justice of Peace order.',Allow,w,'Vacate order and dismiss respondent 4’s application. Reserve property issues for competent forums and preserve remedies for independently disclosed offences.')
 if i==119:
  cite('PLD 2001 SC 384','Limits on filling gaps in prosecution evidence')
  add('Criminal appeal','Muhammad Feroz','prosecution','Challenge order allowing further evidence.',Allow,w,'Vacate the order and dismiss the prosecution’s section 540 application.',quote('Sequel to the discourse above','prosecution is dismissed.'))

 if i==117:
  cite('2023 SCMR 308','Effect of challan submission on bail cancellation')
  add('73505-CB/2023','Muhammad Rafie','Ghaneem Aabir','Cancel respondent 1’s pre-arrest bail.',Allow,quote('Since respondent No.1 was not entitled','embargo for cancellation of bail'),'Set aside the grant and recall pre-arrest bail. Civil Lines SHO to proceed according to law. Findings remain tentative.')
 if i==136:note='Extracted refusal ends a quotation. Present petition allowed. Check attribution of pension discussion before assigning grounds.'

 if i==48:
  cite('PLD 2002 Lahore 78','Limits of the magistrate’s inquiry')
  cite('PLD 2018 SC 595','Multiple FIRs about one occurrence')
  add('Inquiry report','Kaneez Fatima','self','Challenge the magistrate’s findings on police liability.',disp,w,'Expunge findings beyond the magistrate’s jurisdiction.',o.split('\n')[0])
  add('FIR request','Kaneez Fatima','respondent 6 and other officials','Direct registration of a separate FIR.',disp,quote('In Mst. Sughran Bibi','brought to his notice.'),'No second FIR. Private complaint remains available.',quote('I would have directed','if so advised.'))
 if i==52:
  cite('2026 SCMR 1395','Benefit of reasonable doubt')
  add('Criminal Appeal 246/2021','Muhammad Iqbal','self','Seek acquittal.',Allow,w,'Set aside conviction, acquit and release unless otherwise required.',o.split('\n')[0])
  add('PSLA 30/2021','Muhammad Arslan','acquitted co-accused','Challenge acquittals.',Deny,w,'Leave the co-accused acquittals intact.',o.split('\n')[-1])
 if i==93:
  cite('PLD 2009 Lahore 362','Quantity-based sentencing policy')
  for name,fine in [('Muhammad Arshad','15,000'),('Muhammad Afzal','20,000')]:
   add('Joint sentencing appeal',name,'self','Seek sentence reduction without contesting guilt.',disp,quote('as the conviction is not being challenged','report (Exh-DA)'),'Maintain conviction. Reduce rigorous imprisonment to time served and fine to Rs.'+fine+' with five months simple imprisonment in default. Apply section 382-B and release unless otherwise required.',quote('Hence, the appellants Muhammad Arshad','other criminal case.'))
 if i==194:
  cite('2001 MLD 1145','Confession following initial plea of not guilty')
  add('Criminal Appeal 316/2015','Muhammad Alamgir','self','Challenge Drug Court conviction and sentence.',disp,w,'Set aside conviction and sentence. Resume trial from prosecution evidence with undertrial status. Trial court to conclude within three months of restarting.')
 if i==10:note='Four petitions expressly infructuous after release. Opening number list omits 290-P. Verify OCR and remaining dockets before assigning the general allowance.'
 if i==129:note='Opening requests post-arrest bail. Operative paragraph remands two pre-arrest matters. Dismissal language describes practice, not this disposition.'
 if i==172:note='Joint dismissal with land recovery and Tawan. Caption identifies only Liaqat Ali Khan etc. Verify individual occupants and possession periods.'
 e=dict(index=i,judgment_id=k,source=x['source_url'],sha256=x['source_sha256'],original_clauses=r['clauses'],evidence=prooflist,authority_evidence=[proof(c['citation']) for c in refs])
 if req:
  assert len(req)==len(dec)==len(prooflist)
  user=dict(facts=f,requests=req,precedents=refs,analogies=[])
  answer=dict(decisions=dec,authorities_in_judgment=[c['citation'] for c in refs])
  target=rows if refs else nocite
  target.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=json.dumps(user,ensure_ascii=False)),dict(role='assistant',content=json.dumps(answer,ensure_ascii=False))]))
  e.update(file='simulation_train' if refs else 'no_citation',line=len(target),input_evidence=[proof(f)] if f in t else x['facts_excerpt_offsets'] if 'facts_excerpt_offsets' in x else x['facts_offsets'])
 else:
  e.update(note=note or 'Pending individual interpretation',prior_flags=r['flags'],reason_candidate=w,order=o)
  hold.append(e)
 audit.append(e)
def write(n,a):
 (out/(n+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in a),encoding='utf8')
for n,l in [('simulation_train',rows),('no_citation',nocite),('audit192',audit),('pending',hold)]:
 write(n,l);print(n,len(l),collections.Counter(d['verdict'] for row in l if 'messages' in row for d in json.loads(row['messages'][2]['content'])['decisions']))

assert len(audit)==len({e['judgment_id'] for e in audit})==192
assert len(hold)+len(nocite)+len(rows)-41==192
for entry in audit:
 if 'line' not in entry:continue
 row=(rows if entry['file']=='simulation_train' else nocite)[entry['line']-1]
 u,d=[json.loads(msg['content']) for msg in row['messages'][1:]]
 assert [z['citation'] for z in u['precedents']]==d['authorities_in_judgment']
 for q,y,e in zip(u['requests'],d['decisions'],entry['evidence'],strict=True):
  assert q['id']==y['id']==e['id'] and all(q[n]==y[n] for n in ('requester','affected','proceeding'))
  for name in ['order','reason','party']:
   z=e[name];assert D[entry['judgment_id']][z['start']:z['end']]==z['quote']
(out/'README.md').write_text("""V4 priority review
simulation_train.jsonl includes the earlier 75-case seed and new source-linked examples. Prior rows 1-12 map to original_audit, 13-18 to review226, 19-41 to audit215 and 42 onward to audit192. Correction: the earlier seed contains 41 cases. All line numbers are one based. no_citation.jsonl is separate. Do not merge pending rows into training.
New IDs bind the request, requester, affected party, decision and evidence. Formal dismissal can coexist with sentencing relief. Shared rulings can yield multiple decisions. Historical numbers and directions are preserved in audit quotes. Request descriptions, relevance and remedy summaries are interpretations. Offsets are Python character indices into local cleaned full_text. Selected excerpts can include OCR errors, judicial quotations or partial sentences. The actual court's cited reports were not independently authenticated. Use for retrospective reconstruction, not blind prediction. Review flags and source matches alone are insufficient to approve labels.
The prior 41 rows retain their original schema. New rows add proceeding. The 3 no-citation rows omit retrieved analogies that did not establish relevance. Related proceedings must stay grouped. No fine-tuning performed.
Rebuild using scripts/judgesim_pilot/review192.py in the repository with prior local V4 outputs.
""".replace('earlier 75-case','earlier 41-case').replace(' Correction: the earlier seed contains 41 cases.',''),encoding='utf8')
dest=Path('judge-simulation/artifacts/JudgeSim-V4-Priority.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for n in ['simulation_train.jsonl','pending.jsonl','audit192.jsonl','no_citation.jsonl','README.md']:z.write(out/n,n)
 z.write(orig/'audit215.jsonl','audit215.jsonl')
 z.write(p/'review226.jsonl','review226.jsonl')
 z.write(v/'audit.jsonl','original_audit.jsonl')
 z.write(__file__,'review192.py')
with zipfile.ZipFile(dest) as z:assert not z.testzip()
