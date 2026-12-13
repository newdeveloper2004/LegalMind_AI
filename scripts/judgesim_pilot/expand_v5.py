import json,re,collections
from pathlib import Path
p=Path("output/finetune/judgesim/structured_v5")
a=list(map(json.loads,(p/'source_audit.jsonl').open('rb')))
d=[(i,y) for i,x in enumerate(map(json.loads,(p/'simulation_train.jsonl').open('rb'))) for y in json.loads(x['messages'][2]['content'])['decisions']]
o=[(i,x) for i,x in d if 'other' in x['operative_actions']]
import gzip,hashlib,zipfile
from tokenizers import Tokenizer
art=Path('judge-simulation/artifacts')
tok=Tokenizer.from_file(str(art/'step957-pilot/checkpoint-957/tokenizer.json'))
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
assert sha(json.dumps([(a[i]['judgment_id'],x['id'],x['remedy']) for i,x in o]).encode())=='90d3476d4eb499ef5ad22b112c439440f5d8d9e03a636339aadf6dbb96fb94c6'
m=json.loads((p/'manifest.json').read_bytes())
for n,h in m['held_out_sha256'].items():assert sha((p.parent/n).read_bytes())==h
tr,va,te=[{x['judgment_id'] for x in map(json.loads,(p.parent/(k+'_meta.jsonl')).open('rb'))} for k in ['train','val','test']]
assert not tr&(va|te) and not va&te and len(va)==273 and len(te)==284
data=list(map(json.loads,(p/'simulation_train.jsonl').open('rb')))
out=p.parent/'structured_v5_1'
out.mkdir(exist_ok=True)
names="""SCP-2019-0803 SCP-2015-0822 SCP-2019-0922 LHC-2015-8007 LHC-2016-1570 LHC-2018-3503 LHC-2019-1015 LHC-2019-0527 LHC-2022-0568 LHC-2025-1627 IHC-2018-0720 IHC-2021-21057 IHC-2025-207123 IHC-2025-202955 LHC-2019-2056 LHC-2021-10206 LHC-2026-1161 IHC-2016-0505 LHC-2017-5278 LHC-2019-4684 LHC-2019-4688 LHC-2019-5227 LHC-2020-0908 LHC-2021-9932 LHC-2024-5004 LHC-2025-5566 LHC-2025-2701 LHC-2026-4035 SHC-2026-327567 IHC-2022-82350 IHC-2021-30403 IHC-2023-145714 IHC-2025-225447 LHC-2021-4604 LHC-2022-0549 LHC-2024-2309 LHC-2025-0788 LHC-2026-3100 SHC-2026-328363 SHC-2026-326399 SHC-2026-326239 IHC-2017-0364 IHC-2019-8371 IHC-2020-11439 IHC-2021-69168 SCP-2013-0727 SCP-2015-0731 SCP-2017-0972 SCP-2020-1059 SCP-2020-1143 SCP-2017-1183 SCP-2021-1376""".split()
needed=set(names)|{e['judgment_id'] for e in a}
assert len(needed)==535+len(names) and needed<=tr
docs={x['judgment_id']:x for x in map(json.loads,gzip.open('output/court_judgments/cleaned_judgments.jsonl.gz')) if x['judgment_id'] in needed}
tags={}
for l in """0 exchange_plot deliver_possession
1 preserve
2-3 refuse_discharge continue_inquiry
4 waive_appearance permit_evidence
5 refuse_leave preserve_bail
6 refuse_leave limitation
7 refuse_second_fir
8 reconsider
9-11,79,82-83,85,146-148,150 refuse_enhancement
12-13 issue_passport report_compliance
14,93-95,97-100 grant_bail require_security
15,61 close_as_infructuous
16 transfer_custody regulate_visits
17 invalidate
18-20 preserve prescribe_requirements
21,33,35,50,59,105,111,119-120,122,128 dismiss_nonmaintainable
22 decline_intervention continue_investigation
23,27,29,45,47,51,54,60,116,127 dismiss_in_limine
24,28 decline_jurisdiction
25,39,110 dismiss_in_limine preserve
26 refuse_for_delay
30 dismiss_time_barred
31 recall_witness cross_examination
32,36,37,40,56,63,113,123,129 decline_intervention
34 deny_correction award_costs
38,107,117,125 dismiss_premature
41 dismiss_with_applications
42 dismiss_nonmaintainable reject_on_merits
43 refuse_stay
44 reject_service_claim
46 refuse_transfer
48,77-78,81,84,143-144,149 decline_death_confirmation
49,92 preserve
52 refuse_leave preserve_confiscation
53 decline_intervention continue_promotion_process
55 revoke_suspension return_to_custody custody_credit discharge_sureties
57 refuse_reimbursement
58 continue_proceedings
62 close_as_infructuous preserve_acquittal
64 refuse_restoration
65 fix_compensation award_interest
66 stay_suit
67 reject_plaint
68 limit_recovery modification
69 invalidate decline_declaration award_costs
70 issue_certificate
71 refuse_parallel_enforcement
72 reconsider
73 deny_dower award_dowry_or_value
74-76 deny_back_benefits
80 pay_conditional_arrears
86,88 dismiss_in_limine refuse_enhancement
87,89 dismiss_in_limine preserve_acquittal
90 refuse_capital_restoration
91 refuse_leave refuse_capital_restoration
96 close_as_infructuous award_costs
101 verify_entitlement allot_or_compensate
102 dismiss_suit conditional_possession
103 invalidate unfreeze_accounts
104 refuse_regularization
106 dismiss_reference transmit_order
108 refuse_upgrade
109,163-164 deny_relief
112,176 dismiss_no_standing
114 refuse_enforcement
115 enforce_order conditional_payment
118 dismiss_in_limine award_costs report_compliance
121 permit_evidence
124 dismiss award_costs
126 refuse_leave limitation
130 reject_allotment
131 dismiss refuse_enhancement
132 close_as_infructuous refuse_suspension
133 award_interest
134 convert_to_appeal award_interest
135-137 dismiss modification fix_compensation
138 reject_on_merits preserve_attachment
139 exclude_regulatory_duty
140 apply_notification
141 uphold_marriage deny_jactitation
142 award_maintenance award_dower
145 refuse_leave preserve_acquittal
151-152 enhance_compensation award_interest
153 deny_property_share
154-155 refuse_mandamus
156 reject_vires_challenge preserve
157 dispose_with_observations
158 refuse_mandamus dismiss_no_standing
159 invalidate
160-162 remove_contribution enforce_terms
165-166 limitation close_as_infructuous
167 deny_markup
168 deny_charges
169 restrict_allotments
170 conditional_forfeiture
171 approve_scheme
172-174 reject_objection dismiss_with_applications
175 correct_mutation""".splitlines():
 ns,*actions=l.split()
 for group in ns.split(','):
  b,*end=map(int,group.split('-'))
  for n in range(b,(end or [b])[0]+1):
   assert n not in tags
   tags[n]=actions
assert set(tags)==set(range(177))
changes=[];labels={}
for n,(i,x) in enumerate(o):
 labels[i,x['id']]=tags[n]
 changes.append(dict(line=i+1,judgment_id=a[i]['judgment_id'],id=x['id'],remedy=x['remedy'],actions=tags[n],order=a[i]['order']))
for i,row in enumerate(data):
 y=json.loads(row['messages'][2]['content'])
 for x in y['decisions']:
  if x['operative_actions']==['other']:x['operative_actions']=labels[i,x['id']]
  if i in (51,60,63):x['relief_extent']='partial'
  if i==354 and x['remedy'].startswith('Decline'):x['operative_actions']=['preserve']
  if i==68 and 'No sentence remains' in x['remedy']:x['operative_actions']=['refuse_enhancement']
  if 'decline_death_confirmation' in x['operative_actions']:x.update(formal_verdict='Answered in negative',relief_extent='none')
 row['messages'][2]['content']=dump(y)
cases="""11|800|2800|Waqar A. Shamsi;Muhammad Arshad|Challenge homicide, ransom and terrorism convictions|AP|preserve acquit set_aside custody_credit|Circumstances support homicide but the anonymous ransom calls were not linked to the accused.|Maintain homicide convictions and sentences. Acquit on ransom and related terrorism counts with custody credit. Convert the jail petition to appeal.
14|693|2950|Appellants other than Shahbaz Ahmed|Challenge convictions on multiple counts|PP|set_aside preserve custody_credit|Doubt affects the specified counts while admissions support other offences.|Set aside convictions under sections 302(b), 324 and 337L(2) PPC and sections 7(a) and 9 ATA. Preserve remaining convictions with remissions and custody credit.
+|Shahbaz Ahmed|Challenge convictions on multiple counts|PP|set_aside preserve|The record distinguishes his participation from that of the other appellants.|Set aside convictions under sections 302(b) and 324 PPC. Uphold the remaining sentences as previously modified.
24|1009|3950|Karim Nawaz Khan|Review refusal of leave after compromise|AF|recall_order convert_to_appeal|The accepted compromise changes the basis of the earlier decision.|Recall the earlier order and convert the petition into an appeal.
+|Karim Nawaz Khan|Determine the effect of compromise on convictions and sentence|PP|acquit modification preserve custody_credit|The compromise applies to the homicide counts but does not extinguish the separate terrorism offences.|Acquit on the three homicide counts. Convert the terrorism death sentence to life with fine retained and a default term. Count the served section 21-L sentence concurrently and give custody credit.
55|576|2960|Shoaib Khan|Challenge narcotics conviction and sentence|DP|preserve modification custody_credit|First offender status and the nature of the substance mitigate punishment.|Maintain conviction and fine but reduce death to life imprisonment with custody credit.
+|Fazal Khaliq|Challenge narcotics conviction and sentence|DN|preserve|The court found no basis for extending the sentence change on the companion appeal to this appellant.|Leave the conviction and sentence intact.
+|Trial court|Confirm Shoaib Khan’s death sentence|RN|decline_death_confirmation|The mitigating circumstances justify life imprisonment instead.|Answer the capital reference in the negative.
60|428|2503|Tanvir Ahmad|Challenge conviction and sentence|DP|preserve modification custody_credit|The unproved motive and circumstances of the incident mitigate sentence.|Maintain conviction, compensation and default term. Reduce death to life imprisonment with custody credit.
+|Trial court|Confirm capital sentence|RN|decline_death_confirmation|The mitigating circumstances weigh against capital punishment.|Decline confirmation.
64|406|2060|Asim Nawaz alias Kaleem Nawaz|Challenge convictions and sentences|DP|preserve modification|First conviction and prospects of rehabilitation support leniency.|Maintain convictions and fines. Reduce both prison terms to time served and shorten both default terms.
75|366|2630|Muhammad Rashid|Challenge conviction and sentence|DP|preserve modification|Youth and first conviction support rehabilitation.|Maintain conviction and fine. Reduce imprisonment to time served and shorten the default term.
79|398|2380|Muhammad Sohail alias Samma|Challenge conviction and sentence|DP|preserve modification custody_credit|The conviction stands but deficiencies in the alleged motive mitigate punishment.|Reduce death to life imprisonment with custody credit.
+|Mumtaz Bibi|Challenge conviction and sentence|AF|acquit release|The last-seen evidence lacks corroboration against this appellant.|Acquit and release unless otherwise required.
+|Trial court|Confirm capital sentence|RN|decline_death_confirmation|The principal appellant qualifies for sentence mitigation.|Decline confirmation.
104|262|3605|Atif Abbas|Challenge convictions and sentences|DP|set_aside modification preserve custody_credit|Proof of possession supports the substantive counts but does not sustain the separate terrorism count.|Set aside the terrorism conviction. Reduce the explosives sentence. Maintain forfeiture and the arms conviction and sentence. Run terms concurrently with custody credit.
116|611|3650|Muhammad Rafi alias Muhammad Rafique|Challenge conviction and sentence|DP|preserve modification custody_credit|The court found the conviction supported but considered the lesser sentence appropriate.|Maintain conviction, compensation and default term. Convert death to life with custody credit.
+|Muhammad Shafique|Challenge conviction and sentence|DP|preserve modification conditional_payment discharge_sureties|Mitigation affects imprisonment without extinguishing compensation for injury.|Reduce section 324 imprisonment to time served. Maintain Daman subject to custody on nonpayment. Discharge surety and cancel bonds.
+|Trial court|Confirm capital sentence|RN|decline_death_confirmation|Life imprisonment replaces the capital sentence.|Decline confirmation.
131|361|2160|Suleman Khan|Challenge narcotics sentence in connected appeals|TP|modification custody_credit release|The quantity found proved does not exceed the life sentence threshold and substantial time was served.|Reduce life imprisonment to time served with custody credit. Release unless otherwise required.
142|438|2490|Javed Khan;Aziz Ahmad|Challenge narcotics conviction and sentence|DP|preserve modification custody_credit release|First offenders without criminal records had served substantial terms.|Maintain conviction. Reduce imprisonment to time served with custody credit and release unless otherwise required.
156|434|2270|Muhammad Adeel|Seek leniency on sentence|DP|preserve modification custody_credit|Conviction was no longer contested and the record supported leniency.|Reduce imprisonment to time served. Maintain conviction, fine, default sentence and custody credit.
157|492|1753|Rehan Akbar;Muhammad Yousuf Sindhu|Review electronic crime conviction and sentence|DP|preserve modification custody_credit|Use of the petitioners’ bank accounts did not justify punishment equal to that of the principal accused.|Maintain conviction. Reduce imprisonment and impose fine with default imprisonment and custody credit.
74|2724|4850|Petitioners|Challenge confidentiality of audit selection parameters|PP|invalidate direction preserve|General confidentiality can coexist with disclosure of the particular basis for an individual selection.|Preserve general confidentiality. Set aside refusals and direct disclosure of the applicable risk parameter upon request. Leave other issues open.
93|2212|3890|Petitioners|Seek departmental examination under previous rules and regularization|PP|direction refuse_regularization|The earlier examination entitlement survives but does not establish a right to regularization.|Direct the departmental Part-II examination under prior rules. Decline regularization.
124|891|3456|Petitioners|Challenge removal from the governing board|PP|direction revoke_suspension report_compliance|The parties narrowed the dispute and steps towards restoring membership were already underway.|Direct completion of formalities and notification for board inclusion. Vacate the interim suspension, decline moot relief and require a compliance report.
135|586|8080|Legal heirs of Muhammad Saleem Khan|Restore written statement rights in WP 360/2016|PP|set_aside permit_evidence cross_examination award_costs|A missing portion of the record should not defeat the defence, although delay justifies costs.|Set aside the revision ruling only as to refusal of the heirs’ written statements. Preserve existing evidence and permit defence evidence and cross-examination subject to costs.
+|Petitioners in WP 361/2016|Challenge closure of the defence in WP 361/2016|AF|set_aside permit_evidence cross_examination award_costs|Uncertainty in the order sheet should not prevent participation. Delay warrants costs.|Set aside both challenged orders. Permit written statements, evidence and cross-examination without discarding the existing record. Require costs before participation.
62|2203|4190|Petitioner|Challenge the minor’s travel restriction|TU|remove_restriction preserve_jurisdiction|The pending guardianship dispute belongs before the Guardian Judge.|Remove the minor from the exit control list immediately. Leave the underlying matter to independent determination.
69|1788|3740|Petitioner company|Seek registration of charge|TU|register_charge conditional_payment|Registration duties can be enforced while safeguarding the accountability proceedings.|Direct registration of the charge and security documents. Require a court deposit subject to the outcome and application for withdrawal.
70|1562|3290|Al-Arabia Sugar Mills|Seek registration of charge|TU|register_charge direction|The competent authority permitted the transaction in question.|Direct registration of charge and security documents in line with the authorization. Observe the stated permission process for future transactions.
76|388|1610|Petitioner|Restore opportunity to file written statement|AF|set_aside award_costs permit_defence|Delivery of the plaint was not established.|Set aside closure subject to payment of costs. Give one opportunity to file the defence and close the right on default.
82|469|2450|Petitioner|Challenge commission proceedings|TU|direction interim_protection|Jurisdiction depends on the complainant’s status and nature of the dispute.|Require the Commission to hear all parties, determine jurisdiction and issue a reasoned decision. Prohibit adverse action meanwhile.
89|2828|4380|Petitioner|Challenge luxury house tax recovery|TU|direction interim_protection|The collecting authority should hear objections before enforcing disputed liability.|Direct respondent 3 to hear objections and decide under the rules. Bar coercive recovery pending decision.
107|441|1930|Petitioner|Seek appointment consideration under Rule 17-A|TU|reconsider direction|Omission of the rule operates prospectively. Eligibility is for the appointing authority.|Require respondent 2 to reconsider entitlement to additional marks under the applicable conditions.
110|542|2410|Petitioner|Restore defence in Family Court|AF|permit_defence award_costs|A merits hearing warrants a further opportunity despite procedural default.|Allow a written statement after payment of costs. Permit proceedings on default and an application to reopen by aggrieved private respondents.
113|2171|4370|Petitioners|Challenge fertilizer testing and adverse measures|TU|reconsider interim_protection|Sampling and testing safeguards require individual assessment.|Require lawful reconsideration of each case and bar adverse action until fresh determination.
119|612|2596|Khizar Hayat|Contest execution of ejectment and seek time|TP|extend_time conditional_payment|Students need arrangements for relocation but the tenancy cannot be extended as of right.|Allow limited time to vacate conditional on timely rent and dues. End the extension on default. Require upkeep and no assumed further extension.
127|990|1700|Petitioners|Seek protection and quashing of the FIR|TP|direction interim_protection|The reported consensual marriage and threats warrant protection while the police report requires judicial consideration.|Direct lawful protection against harassment. Leave the report for orders of the magistrate rather than quashing the FIR.
146|400|1780|Petitioner|Seek opportunity to lead defence evidence|TU|permit_evidence award_costs cross_examination|Merits adjudication warrants a final opportunity but the delay warrants costs.|Permit oral and documentary evidence on the fixed date subject to costs and cross-examination. Recall the concession on default.
151|339|2260|Petitioner|Challenge closure of written statement|TU|set_aside permit_defence award_costs|The closure did not conform to section 26A but the prolonged delay warrants costs.|Set aside closure and allow one final opportunity subject to payment of costs to plaintiffs.
155|939|2700|Petitioner|Challenge charging order and trial procedure|TU|preserve direction|Expedited hearings remain permissible if the right to a fair trial is protected.|Leave the charging order intact. Require compliance with Article 10-A throughout trial.
160|401|2020|Petitioner|Seek interim return of vehicle|AF|return_property require_security|Registration records establish the claimant’s right to possession.|Release the vehicle on solvent surety and require production when directed.
88|579|2240|Malik Usama Bin Tahir Awan|Seek pre-arrest bail|AF|grant_bail require_security|The investigation did not establish why the injured person could not give a statement.|Confirm interim bail on bond with one matching surety.
103|415|2160|Petitioner|Seek pre-arrest bail|AF|grant_bail require_security|The missing meter record leaves open possible improper implication.|Confirm interim bail subject to a fresh bond with one matching surety.
108|574|2280|Ch. Pervaiz Elahi|Seek post-arrest bail|AF|grant_bail require_security|The material requires further inquiry into guilt.|Grant post-arrest bail on bond with two matching sureties to the trial court’s satisfaction.
114|492|2010|Petitioners|Seek pre-arrest bail|AF|grant_bail require_security|The court considered the risk of irreparable harm on arrest.|Confirm interim protection subject to bonds with a matching surety for each petitioner.
123|432|1930|Umar Farooq|Seek pre-arrest bail|AF|grant_bail require_security|A strong case for release after arrest makes brief incarceration unjustified.|Confirm interim pre-arrest bail subject to fresh bonds with one matching surety.
125|389|1730|Abdul Qadeer;Muhammad Shoaib|Seek post-arrest bail|AF|grant_bail require_security|The offence falls outside the prohibitory clause and no sufficient exception was established.|Grant bail subject to solvent surety and a matching personal bond for each applicant.
128|335|1900|Applicant|Seek post-arrest bail|AF|grant_bail require_security|The investigation and remaining material indicate further inquiry without a demonstrated need for continued custody.|Grant bail subject to solvent surety and a matching personal bond.
129|420|1490|Mangal|Seek post-arrest bail|AF|grant_bail require_security|The investigation is complete and disputed evidence requires further inquiry.|Grant bail on solvent surety with a matching personal bond.
138|441|1960|Asma Alamgir|Seek protective bail to appear before the competent authority|TU|grant_bail require_security direction|Limited protection facilitates appearance before the competent authority.|Grant time-limited protective bail on solvent security and a matching personal bond. Require prompt appearance after arrival and cooperation in the inquiry.
143|706|2180|Asif Ali Zardari|Seek post-arrest bail on medical grounds|AF|grant_bail require_security|In the medical circumstances refusal would amount to premature punishment.|Grant medical bail subject to bonds with one matching surety to the Accountability Court’s satisfaction.
145|518|2110|Hassan Ali Raja|Seek pre-arrest bail|AF|grant_bail require_security direction|Further inquiry justifies bail despite alleged abscondence.|Grant pre-arrest bail subject to fresh bonds and require attendance in the competent court proceedings.
149|176|1950|Masood ur Rahman Abbasi|Seek bail following arrest|AF|grant_bail require_security|The judicial interest implicated in the allegations warrants particular safeguards for impartial adjudication.|Grant bail on bonds with one matching surety.
2|706|2500|Review petitioners|Challenge enhancement of life sentences without notice|AF|invalidate modification|Enhancing punishment without an opportunity to show cause was a jurisdictional defect apparent on the record.|Declare the enhancement to death without jurisdiction.
3|693|1758|Ch. Muhammad Ashfaq|Seek leave against refusal of bail in three connected petitions|DN|refuse_leave refuse_bail expedite_trial|The trials were underway and the court declined detailed merits review at this stage.|Refuse leave in all three matters. Expedite trial provided the petitioner or his representatives do not delay it.
26|605|2400|Petitioner|Seek bail|AF|convert_to_appeal grant_bail require_security|The investigation neglected material alternatives and further inquiry was necessary.|Convert to appeal and admit to bail on bonds with two personal recognizance bonds.
30|566|2060|Babar Hussain|Challenge refusal of post-arrest bail|AF|convert_to_appeal grant_bail require_security|Competing versions of the allegation require further inquiry.|Convert to appeal and grant bail subject to bond and a matching surety.
32|668|1353|Jahanzeb Khan|Seek post-arrest bail|AF|convert_to_appeal grant_bail require_security|The report omits particulars of the financial obligation and the investigation is complete.|Convert to appeal and release on bond with two matching sureties.
35|540|2320|Muhammad Juman|Challenge the reduction of sentence to time served|AF|set_aside remand suspend_sentence require_security|The maintained conviction did not permit the substituted punishment without addressing the proper statutory classification.|Set aside the appellate order and restore the pending jail appeal for prompt hearing. Suspend the trial sentences of respondents 2 to 5 subject to bonds and sureties.
51|1606|4320|Zakia Begum and co-appellant|Seek modification of property relief in Civil Appeal 10-Q|PP|modification award_interest preserve|The daughters have inheritance rights but purchasers for value without notice are protected.|Preserve the sale. Determine the daughters’ shares of proceeds and require payment with bank-rate markup from sale until payment. Recognize inheritance shares in the remaining estate.
+|Shams-ul-Islam Khan and others|Challenge inheritance decree in Civil Appeal 1273|DN|preserve|No sufficient defect in the decree or independent source of funds was established.|Maintain the decree subject to the connected modification.
+|Zakia Begum and co-appellant|Challenge rejection of contempt proceedings in Criminal Appeal 4-Q|DN|preserve|The court found no basis to disturb the rejection of the contempt application.|Leave dismissal of the contempt application intact."""
groups={}
for line in cases.splitlines():
 bits=line.split('|')
 if bits[0]!='+':
  i,b,h=map(int,bits[:3]);groups[i]=(b,h,[]);bits=bits[3:]
 else:bits=bits[1:]
 groups[i][2].append(bits)
for k,(i,(b,h,clauses)) in zip(names,groups.items(),strict=True):
 if i==143:continue # duplicate of IHC-2019-8373
 doc=docs[k];t=doc['full_text'];v=' '.join(t.split())
 f=v[b:h].strip().rsplit('. ',1)[0].rstrip('. ')+'.'
 match=re.search(r'\s+'.join(map(re.escape,f.split())),t)
 assert match and len(f)>500,(i,f[-60:])
 end=match.end();l=max(end+1,len(t)-(4400 if i==116 else 5000 if i==51 else 2500))
 assert len(t)-l>1000
 order=t[l:]
 qs=[];ys=[]
 for who,request,code,actions,why,remedy in clauses:
  for person in who.split(';'):
   affected={55:'Shoaib Khan',60:'Tanvir Ahmad',79:'Muhammad Sohail alias Samma',116:'Muhammad Rafi alias Muhammad Rafique'}.get(i) if person=='Trial court' else person
   fields=dict(id=len(qs)+1,requester=person,affected=affected)
   proc='Review' if i==2 else 'Criminal petitions' if i==3 else 'Bail petition' if i in (26,30,32) else 'Sentence reference' if person=='Trial court' else ('Review' if i==24 and not qs else 'Criminal revision' if i==157 else 'Appeal' if i<62 or i in (64,75,79,104,116,131,142,156) else 'Civil revision' if i==146 else 'Bail application' if 'bail' in request else 'Petition')
   qs.append(dict(**fields,proceeding=proc,current_request=request))
   ys.append(dict(**fields,reasoning=why,formal_verdict=dict(A='Allowed',D='Dismissed',R='Answered in negative',P='Partly allowed',T='Disposed with directions')[code[0]],relief_extent=dict(F='full',P='partial',N='none',U='undetermined')[code[1]],operative_actions=actions.split(),remedy=remedy))
 data.append(dict(messages=[data[0]['messages'][0],dict(role='user',content=dump(dict(facts=f,requests=qs))),dict(role='assistant',content=dump(dict(decisions=ys)))]))
 a.append(dict(line=len(data),judgment_id=k,source=doc['source_url'],sha256=sha(t.encode()),facts_offsets=[match.span()],order_offsets=[l,len(t)],order=order,origin='v5.1',reason_context=t[max(end,l-1400):l]))
grams=[];all_d=[]
for j,(row,e) in enumerate(zip(data,a,strict=True)):
 t=docs[e['judgment_id']]['full_text'];l,h=e['order_offsets'];assert sha(t.encode())==e['sha256'] and e['order']==t[l:h] and max(b for _,b in e['facts_offsets'])<=l
 msg=row['messages'];u,y=[json.loads(x['content']) for x in msg[1:]]
 assert ' '.join(u['facts'].split())==' '.join(' '.join(t[b:h].split()) for b,h in e['facts_offsets']),j
 w=re.findall(r'\w+',u['facts'].lower());gr=set(zip(*(w[n:] for n in range(7))))
 if j>=535:
  assert not any(len(gr&g)>.5*min(len(gr),len(g)) for g in grams),(j,e['judgment_id'])
 grams.append(gr)
 for req,dec in zip(u['requests'],y['decisions'],strict=True):
  assert all(req[n]==dec[n] for n in ['id','requester','affected'])
  assert dec['operative_actions'] and 'other' not in dec['operative_actions'] and dec['remedy'] not in u['facts'] and dec['reasoning'] not in u['facts']
  all_d.append(dec)
 lengths=[len(tok.encode(x['content'],add_special_tokens=False).ids) for x in msg]
 e.update(token_upper=sum(lengths)+64,output_upper=lengths[2]+16)
 assert e['token_upper']<=8192 and e['output_upper']<=2048,(j,lengths)
def save(name,rows):(out/name).write_bytes(''.join(dump(x)+'\n' for x in rows).encode())
save('simulation_train.jsonl',data);save('source_audit.jsonl',a);save('resolved_actions.jsonl',changes);save('additions.jsonl',data[535:])
def counts(dd):return dict(requests=len(dd),formal=collections.Counter(x['formal_verdict'] for x in dd),extent=collections.Counter(x['relief_extent'] for x in dd),actions=collections.Counter(t for x in dd for t in x['operative_actions']))
report=dict(judgments=len(data),all=counts(all_d),added=counts(all_d[751:]),held_out_sha256=m['held_out_sha256'],max_output=max(e['output_upper'] for e in a),max_total=max(e['token_upper'] for e in a))
assert len(data)==586 and len(all_d)==818 and len(changes)==177
assert not any(set(x['operative_actions']) & {'other','unknown','unclassified'} for x in all_d)
report.update(resolved=len(changes),added_judgments=len(data)-535)
(out/'README.md').write_text("""# JudgeSim V5.1

Train only on simulation_train.jsonl. Additions is a subset. Do not feed the audit or resolved action evidence to the model. One row represents one judgment and may have multiple decisions. Earlier V5 remains unchanged. Rebuild with scripts/judgesim_pilot/expand_v5.py from the repo root after building V5.

Source audit links each decision group to the cleaned corpus via judgment ID, source URL, full_text SHA256 and half-open character ranges. For new material the order range is an evidence window, not a sentence boundary. Summaries, role labels and tag assignments are editorial. Earlier V5 reviews are inherited. All original 177 other labels are mapped using reviewed remedy wording, with source order evidence attached. Older evidence can refer to earlier paragraphs. The script checks provenance and literal facts, not semantic correctness. The local cleaned corpus can contain OCR and reporting errors.

Formal outcome, extent for the current request and operative actions are distinct. A dismissed appeal with a reduced sentence gives partial relief. A negative death reference refers to nonconfirmation, not dismissal of the accused's appeal. Directions can leave extent undetermined. A common request may cover joint parties. Specific court-imposed sums, terms and deadlines are retained in evidence, not required predictions. Some old targets contain order-only details. Tags are descriptive and include rare actions. The existing scorer for V3/V4 cannot directly consume this schema or evaluate every tag. Do not interpret zero unclassified entries as independent legal validation.

New inputs use opening excerpts and request descriptions, without judgment-selected authorities. Some reasons rely on material outside those excerpts. Checks exclude held-out IDs, verify frozen hashes and compare new facts to prior examples using seven-word overlap. Related litigation may still exist. Local tokenizer counts include 64 total and 16 response tokens of margin. Recheck with the final chat template.
""",encoding='utf8')
files=['simulation_train.jsonl','additions.jsonl','source_audit.jsonl','resolved_actions.jsonl','README.md']
report['sha256']={f:sha((out/f).read_bytes()) for f in files}
(out/'manifest.json').write_text(json.dumps(report,indent=2))
dest=art/'JudgeSim-Structured-V5.1.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files+['manifest.json']:z.write(out/f,f)
 z.write(__file__,'expand_v5.py')
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None and all(sha(z.read(f))==report['sha256'][f] for f in files)
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==data
print(report['all']['formal'],report['all']['extent'],report['max_output'],report['max_total'],dest.stat().st_size)
