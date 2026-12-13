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
old=base/'structured_v4_wider'
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
pat=r'remand|afresh|de novo|partly|partial|to the extent|modified|sent back|reconsider'
pool=[k for k,x in L.items() if x['facts'] and x['facts'] not in seen and has(pat,x['court_order'])]
def get(i):return L[pool[i]]
sha=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads((v/'manifest.json').read_bytes())
assert sha(corpus.read_bytes())==m['corpus_sha256']
assert len(va)==273 and len(te)==284 and not tr&(va|te)
for name,h in m['held_out_sha256'].items():assert sha((base/name).read_bytes())==h
rows=read(old/'simulation_train.jsonl')
seen={json.loads(y['messages'][1]['content'])['facts'] for y in rows}
data="""74|Land acquisition appeal|National Highway Authority, Islamabad|Challenge land compensation fixed on reference|P|Fix Rs.15,00,000 per acre plus 15% compulsory acquisition charges and 8% compound interest from possession to payment of enhanced compensation|Respondent No.1
90|Appeal against return of plaint|Ovex Technologies (Private) Limited|Reverse order dated 10.10.2017 returning plaint|A|Set aside return. Suit to proceed against respondents other than En Pointe and respondents 4 and 5. No costs
90|Section 4 application|En Pointe|Stay proceedings for arbitration|A|Stay suit against En Pointe. Ovex may pursue dispute under section 8.07 of agreement. No costs|Ovex and En Pointe
90|Suit against employees|Ovex Technologies (Private) Limited|Pursue claims against respondents 4 and 5|D|Reject plaint against respondents 4 and 5. No costs|Respondents 4 and 5
21|WP 15138/2020|Roshan Din|Challenge Family Court maintenance order dated 18.09.2019|A|Set aside order. Trial court to hear both sides and decide afresh within 30 days of receipt
32|WP 3428/2018|Shehzad A. Siddiqui|Challenge reversion to BS-16|A|Set aside reversion portion of 15.08.2018 order. Secretary Ministry of Science and Technology to hear petitioner and decide afresh considering documents identified in paragraphs 5 to 15
44|First Appeal 18/2021|Faryal Saleem and others|Challenge recovery decree of 26.11.2020|P|Limit respondent No.1’s recovery to Rs.32,000 training expenses and Rs.43,000 for one month’s salary. Deny remainder and draw amended decree|Nayatel
54|Consumer appeal|Muhammad Younas Qureshi|Challenge dismissal of consumer suit|A|Set aside order dated 17.01.2013. Consumer Court Rawalpindi to allow both parties evidence and decide within two months of certified copy receipt
63|Criminal Petition 860/2019|Tariq Saeed|Seek leave against criminal judgment of 13.06.2019|P|Convert to appeal. Reduce imprisonment from seven years to five. Maintain Rs.1,63,00,000 fine and confiscation of farmhouse in favour of State
81|Petition 822/2021|Muhammad Khalid Munir|Challenge restoration of respondent No.1’s suit|A|Set aside restoration. Return to Civil Court with application to revive the restoration application treated as pending. Parties to appear on 14.10.2021 for hearing and decision|Nazar Sadiq
97|RFA 412/2020|Muhammad Ashraf|Challenge decree in specific performance proceedings|A|Set aside judgment and decree. Civil Court to decide afresh after allowing evidence and framing preliminary or detailed issues at its discretion
101|WP 213/2017/BWP|Shazia Parveen|Challenge dower payment finding|P|Remand only payment of dower under column 16 of Nikahnama to trial court. Permit fresh evidence if needed
103|RFA 24/2022|Anser Mehmood|Challenge decree concerning damages for malicious prosecution|A|Set aside order and decree of 14.12.2021. Trial court to record both parties’ evidence and decide suit afresh. No costs
134|RFA 01/2019|Muhammad Akram|Challenge decree on promissory note|A|Set aside judgment and decree of 15.11.2018. Decide suit afresh after permitting respondent additional evidence and verifying appellant’s signatures on note
147|Regular first appeal|Tanveer Spinning and Weaving Mills (Pvt.) Limited|Challenge Banking Court judgment on res judicata|A|Set aside judgment. Banking Court to treat matter as pending, take evidence on issues already framed and decide expeditiously. Those present to appear 20.03.2019
164|RFA 70/2020|Rana Masood Iqbal|Challenge ex parte decree based on alleged oral agreement|A|Set aside judgment and decree dated 07.01.2020 without remand or costs
62|WP 27113/2024|Saadia Khalil|Seek permission for minor to study in USA|A|Modify appellate judgment to permit travel for education. Mother to appear before Guardian Court and give current residence and US school name and address. Father may seek cancellation there on breach of undertaking or conditions|Minor child
82|WP 177608/2018|Hascol Petroleum Limited|Challenge Rent Registrar order of 18.01.2018|A|Set aside order. Rent Registrar to decide afresh treating tenancy as twenty years only
83|WP 37228/2016|Sheikh Abdul Waheed and others|Challenge tribunal judgment of 27.09.2016|T|Set aside judgment. Punjab Labour Appellate Tribunal Lahore to treat appeal against petitioners as pending and decide afresh by reasoned order addressing identified issues
86|RSA 188/2016|Shamim Bibi|Challenge treatment of deficient court fee on appeal|A|Set aside order. Lower appellate court to fix time for deposit of requisite fee and decide merits afresh preferably within 60 days of receipt. Office to transmit copy for compliance
88|Writ petition|Syed Usman Khalid|Challenge rent appeal judgment of 20.01.2016|A|Set aside judgment. Appellate court to decide respondent No.1’s appeal afresh, expected within one month of receipt. It may reconsider bona fide need given expired commercial lease. No costs
91|Criminal Revision 14/2022|Muhammad Shahzad alias Dad|Challenge refusal of exemption from personal attendance|A|Set aside order dated 20.01.2022. Trial court to treat section 540-A application as pending and reconsider all circumstances preferably within a fortnight of receipt
93|WP 1436/2025|Hina|Challenge maintenance determination|P|Set aside only minor’s maintenance quantum. Appellate court to hear both sides, permit necessary additional evidence and give reasoned assessment of past and future maintenance accounting for special needs, welfare and father’s means, preferably within two months of receipt|Abu Bakar
121|RFA 69/2016|Ahmed Ali|Challenge recovery decree of 09.03.2016|P|Modify decree of Rs.60,08,756 by excluding Rs.7,48,756. No costs
121|CR 48/2016|Ahmed Ali|Challenge surety condition for leave to defend imposed 15.12.2015|D|Maintain conditional leave. No costs
126|Civil petition converted to appeal|Munawar Ahmed and another|Challenge defamation decree|P|Convert petition to appeal. Reduce damages to Rs.300,000 jointly and severally and require section 9 apology with like manner and prominence|Muhammad Ashraf
162|WP 2526/2023|M/s Abdul Wahab and Enterprises|Challenge CDA tender exclusion and work award|P|Declare refusal to issue tender documents unlawful and arbitrary. Decline declaration against work order to respondent No.6. CDA to bear petitioner’s costs
5|Criminal appeal 264/2025|Ali Khan|Challenge section 302(b) conviction|A|Set aside judgment. Trial Court to conduct proceedings under sections 465–468 Cr.P.C. applying Safia Bano and decide afresh
7|WP 55743/2025|Fauzia Qayyum|Challenge revisional judgment rejecting plaint|A|Set aside judgment dated 13.09.2025. Trial court to treat suit as pending and decide merits preferably within six months of receipt
8|Writ petition|M/s AM Associates|Contest tenfold compensation for unpaid wages|P|Leave agreed salary payable to respondent No.1. Set aside Rs.2,475,830 compensation. Authority must first decide territorial jurisdiction under section 15(1), then if competent reassess compensation, if any, with reasons|Majeed Hassan
25|Finance appeal|Appellants|Challenge Banking Court decree of 04.09.2019|A|Set aside decree and remand cash finance portion only to Banking Court, Bahawalpur. Treat bank suit and leave application as pending. Prioritize decision with daily hearings if necessary. No costs
29|Intra Court Appeal|Daily Khabrain|Challenge ITNE award and judgment of 04.05.2021|P|Set aside both rulings only as to salary in lieu of notice. Maintain gratuity|Abdul Waheed Jamal
34|Writ petition|Yasmeen Yasin|Obtain clear police certificate and delete FIR from internal records|P|Issue Police Character Certificate omitting FIR 99/21 within 15 days of certified copy receipt. Omit it from future certificates too. Decline general database deletion as not maintainable
37|WP 907/2023|Muhammad Ismail and others|Challenge IPO service rules on reserved posts and deputation|P|Void Rule 5(c) from inception only as to reserved CTG posts. Permit temporary section 10 deputations without absorption, encadrement or promotion rights. Preserve Board rulemaking under section 34 subject to federal approval and vested rights. Require statutory appointments and protect regular employees’ progression
39|First Appeal Against Order|Haji Maqsood Ahmad|Reverse order of 24.04.2025 on Order IX Rule 13 application|A|Set aside order. Additional District Judge/Gas Utility Court Lahore to decide afresh by reasoned order preferably within 60 days of certified copy receipt. Allow both parties evidence if necessary. Examine service, knowledge date, concealment and other issues without prejudging merits
45|Writ petition|Saeed Zahir Zada|Seek CNIC restoration|P|Restore CNIC temporarily pending Federal Government decision. Petitioner must supply relevant documents. Preserve lawful citizenship proceedings on credible prima facie material
51|RFA 97/2020|Khushdil Khan Malik|Challenge order and decree of 20.02.2020|A|Set aside both and return suit to Civil Judge 1st Class Islamabad West for fresh decision on merits
52|FAO 64/2025|Indus Motor Company Limited|Reverse denial of interim injunction concerning vehicle|A|Set aside order of 08.04.2025. Trial court to assess prima facie case, balance of convenience and irreparable loss independently of writ, preferably within 30 days of receipt. Both sides maintain status quo on delivery until decision. No costs
52|WP 132/2025|Atif Mahmood Sheikh|Enforce order of 26.11.2024|D|Decline parallel enforcement. Petitioner may oppose injunction before trial court. No costs
60|Writ petition|Arshad Ali|Seek BPS-19 to BPS-20 time scale upgradation from 21.05.2014 with pensionary benefits|A|Set aside order dated 14.02.2017. Respondents to reconsider independently with particular reference to office order dated 30.09.2019
61|WP 64405/2021|Mst. Saira Fatima Sadozai|Challenge investigation transfer of 04.10.2021|T|Set aside transfer. DIG Police (Investigation), Lahore to treat accused’s application as pending and promptly decide afresh with express written reasons. Registrar to send copies to Law Secretary and Punjab IGP. Legislative changes left to government
66|RFA 159/2018|Malik Ehsan Qadir|Set aside ex parte judgment and decree|A|Subject to appellant paying respondent Rs.2,00,000 costs, set aside decree and remand to trial court. Parties to appear 10.10.2025. Give one opportunity to satisfy court-imposed condition. On timely compliance take evidence and decide preferably within one month
69|Civil Revision 358/2022|Naeem Shehzad|Reopen decree dated 25.02.2019|A|Set aside orders dated 24.12.2020 and 22.01.2022 and grant application to set aside decree. Parties to appear 24.12.2022. Trial court to hear defence, frame additional issues if needed and take evidence, concluding fresh proceedings within 30 days, daily if necessary
70|Writ petition|Islamabad Medical and Dental College|Challenge PM&DC admission and penalty decision|A|Set aside Acting Registrar decision and ministerial approval of 11.04.2023 and Council ratification of 15.04.2023. Council to decide afresh preferably within ten days of receipt. Leave complaint merits open. No costs
75|Appeal|Sheikh Shahid Jamal|Challenge NAB property order including receivership|P|Set aside only the appointment of receiver
77|Writ petition|Muhammad Shafeeq|Challenge DG HDIP appointment and pay|P|Limit term to two years from 30.11.2017. Require federal approval of Board salary package under section 8(1). Adjust salary and privileges already drawn if approval refused or less favorable. No costs|Respondent No.4
95|Civil Revision 1792/2016|M/s Shamim & Company (Pvt.) Ltd.|Challenge dismissal of temporary injunction application|A|Set aside dismissal to that extent. Additional District Judge Multan to treat application as pending and decide merits afresh
106|OGRA Application 08/2026|M/s Parco Gunvor Ltd.|Challenge interim relief order of 08.06.2026|A|Set aside order. Respondent No.1 to hear applicant and decide interim relief afresh by reasoned order under section 12(1) and 2024 appeals regulations, preferably within 30 days of certified copy receipt. No coercive recovery of penalty under order of 27.03.2026 until then
109|WP 11961/2016|Ijaz Hamed|Challenge appellate findings concerning gold ornaments|A|Set aside gold findings. Return matter to appellate court for listing on 08.05.2026
111|RFA 198/2016|Bank Al-Falah Limited|Challenge Banking Court decree of 21.09.2016|A|Remand to Banking Court which may allow respondent to reply to bank’s leave to defend application. No costs
114|WP 17377/2016|Muhammad Aftab Zafar|Challenge deferment of promotion consideration|T|Place case before PSB for reconsideration and appropriate orders
117|Constitutional petition|Muhammad Saeed|Challenge family decrees for dower and dowry|P|Deny dower recovery. Decree dowry articles or alternate Rs.3,00,000. No costs|Respondent No.3
131|FAO 35/2017|Khurram Farooq|Challenge Banking Court decision on leave application|T|Banking Court to notify both parties, hear final arguments, consider all material and grounds and decide leave application afresh
136|RFA 48/2025|Adeel Nawaz|Challenge order dated 03.09.2024 and underlying decree|A|Set aside order, judgment and decree. Trial court to decide leave to appear and defend on merits then proceed with suit
144|Civil Revision 38/2019|Muhammad Asif Qureshi and others|Challenge appellate acquittal for injunction breach|P|Uphold willful disobedience finding. Set aside appellate acquittal. Appellate court to redetermine punishment only in light of all relevant circumstances|Hakim Ghulam Murtaza (respondent No.1)
153|WP 3949/2016|Muhammad Afzal and others|Challenge reversal of order reopening ex parte decree|A|Set aside Additional District Judge’s order and restore Civil Judge’s order setting aside decree. Trial court to start afresh allowing written statement, evidence and hearing
161|WP 963/2025|Ahmed and others|Seek restoration of identity and travel documents|P|Temporarily restore CNICs and passports pending competent authority or Federal Government decision. Require relevant documents. Preserve lawful proceedings on credible prima facie material
166|WP 39297/2026|Minor petitioner through her mother|Challenge reduced maintenance for minors|A|Set aside both judgments and decrees. Family Court to reassess maintenance considering children’s needs, interests and welfare and father’s financial capacity and social status|Minor petitioner and her younger brother
172|Writ petition|Security Organizing System Pakistan Private Limited|Challenge EOBI contribution assessment and appeal decision|A|Set aside decisions of 12.12.2018 and 26.08.2019. Authority to hear petitioner under section 12(1), invoke subsection (3) only if conditions met and give reasoned decision on record and submissions within two months of certified copy receipt. Leave liability and amount open"""
enc=lambda x:json.dumps(x,ensure_ascii=False)
groups=collections.defaultdict(list)
for line in data.splitlines():
 i,*fields=line.split('|');groups[int(i)].append(fields)
audit=[]
fresh={21,32,54,81,97,101,103,134,147,82,83,86,88,91,93,5,7,8,25,39,51,52,60,61,66,69,70,95,106,109,111,114,131,136,144,153,166,172}
assert fresh<=groups.keys()
prior=set()
with zipfile.ZipFile('judge-simulation/artifacts/JudgeSim-V4-Wider.zip') as z:
 for name in z.namelist():
  if name.endswith('.jsonl') and 'simulation_train' not in name:
   for e in map(json.loads,z.read(name).splitlines()):
    if name.endswith('balance_audit.jsonl') or e.get('file')=='simulation_train':prior.add(e['judgment_id'])
for i,group in groups.items():
 k=pool[i];x=get(i);t=D[k];a,b=x['order_offsets'];o=x['court_order'];f=x['facts']
 assert k in tr and k not in prior and sha(t.encode())==x['source_sha256'] and o==t[a:b].strip(),i
 assert f not in seen and f=='\n'.join(t[l:r].strip() for l,r in x['facts_offsets']) and o not in f,i
 seen.add(f)
 reasons=[];req=[];dec=[]
 for j,(p,n,q,label,r,*other) in enumerate(group,1):
  w=(x['reason_candidate'] or {}).get('quote')
  def span(start,end):
   l=t.rindex(start,0,a);return t[l:t.index(end,l)+len(end)]
  if i==21:w=span('Besides the court has also not taken','decree is not sustainable.')
  if i==32:w=span('Another curious feature','order dated 15.08.2018.')
  if i==44:w=span('No doubt the company has incurred','public policy principle,')
  if i==54:w=span('The decision of the learned Trial Court, without','against the law.')
  if i==63:w=span('the petitioner is an old man','recorded by both the courts')
  if i==81:w=span('The learned Civil Court has simply','application of the respondent.')
  if i==97:w=span('it needed to frame appropriate issues','onus placed on them.')
  if i==101:w=span('it appears that the admission','decision of the matter.')
  if i==103:w=span('As per the spirit of the principle','damage to the plaintiff resulted.')
  if i==134:w=span('As it is evident from the record that an opportunity','learned trial Court.')
  if i==147:w=span('the Banking Court was not justified','res judicata;')
  if i==164:w='the alleged oral agreement, which has been discussed in detail supra, could not be proved by the respondent / plaintiff.'
  if i==74:w=span('the RWs, who are neither','potential value of the acquired land')
  if i==90:w=[span('the learned Civil Court had erred by returning','arbitration clause in the Agreement.'),span('the claims made by Ovex in its suit','related to the Agreement,'),span('The communication by respondents No.4 and 5','and not otherwise.')][j-1]
  if i==82:w=span('the Respondent has not acted','more than twenty years.')
  if i==83:w=span('However, such an impugned judgment','before it.')
  if i==86:w=span('Since the appeal was duly received','office itself.')
  if i==88:w=span('Therefore, the learned Appellate Court was not correct','learned Rent Controller.')
  if i==91:w=span('the circumstances being made basis','not taken into consideration.')
  if i==93:w=span('The contrary approach adopted','just and fair manner.')
  if i==121:w=span('Since the said cheque No.97229620','Order XXXVII C.P.C.') if j==1 else span('the application for leave to appear and defend that blank cheques','what the guarantee was for.')
  if i==162:w=span('It is not disputed that the plantation work','its original position.')
  if i==61:w=t[t.rindex('Therefore, impugned order does not carry',0,a):t.index(w)+len(w)]
  if i==77:w='It was explicitly stated in the said advertisement that the appointment was to be on contract basis for a period of two years.'
  if i==52:w='pendency of proceedings before one forum does not automatically bar another competent forum from exercising its lawful jurisdiction.' if j==1 else 'Entertaining this writ petition in parallel would not only lead to conflicting findings, but also amount to bypassing the jurisdiction of the civil court which is already seized of the matter.'
  if i==39:w=t[t.rindex('questions relating to due service',0,a):a].strip()
  if i==95:w='The application for grant of temporary injunction should have been decided either way on merits.'
  if i==29:w+=' '+t[t.rindex('The learned Single Judge-in-Chambers failed',0,a):a].strip()
  if i==34:w='The acquittal became final. '+w
  if i==172:w=t[t.rindex('However, since the determination',0,a):t.rindex('This writ petition',0,a)].strip()
  pieces=[w]
  if i==29:pieces=[x['reason_candidate']['quote'],w[len(x['reason_candidate']['quote'])+1:]]
  if i==34:pieces=['This acquittal became final as no appeal was filed.',x['reason_candidate']['quote']]
  assert all(z in (t if i==164 else t[:a]) for z in pieces) and w not in f,i
  reasons.append([[t.index(z),t.index(z)+len(z)] for z in pieces])
  d=dict(id=j,requester=n,affected=other[0] if other else n)
  req.append(dict(**d,proceeding=p,current_request=q))
  dec.append(dict(**d,reasoning=w,verdict=dict(A='Allowed',P='Partly allowed',D='Dismissed',T='Disposed with directions')[label],remedy=r+'.'))
 cs=x['draft']['unassigned_authorities']
 cites=[cs[-1]['citation']] if cs else []
 assert all(c in t for c in cites),i
 u=dict(facts=f,requests=req,analogies=[],precedents=[dict(citation=c,relevance=req[0]['current_request']) for c in cites])
 y=dict(decisions=dec,authorities_in_judgment=cites)
 rows.append(dict(messages=[rows[0]['messages'][0],dict(role='user',content=enc(u)),dict(role='assistant',content=enc(y))]))
 audit.append(dict(fresh_determination=i in fresh,row_index=len(rows)-1,judgment_id=k,source=x['source_url'],sha256=x['source_sha256'],facts_offsets=x['facts_offsets'],order_offsets=[a,b],order=o,reason_offsets=reasons,citations=cites,pool_index=i,order_context=t[max(0,a-500):a]))
out=base/'structured_v4_relief'
out.mkdir(exist_ok=True)
def save(name,data):
 (out/name).write_bytes((''.join(enc(x)+'\n' for x in data)).encode())
assert len(seen)==len(rows)
for row in rows:
 u,y=[json.loads(z['content']) for z in row['messages'][1:]]
 assert [q['id'] for q in u['requests']]==[q['id'] for q in y['decisions']]
def counts(rr):return dict(collections.Counter(d['verdict'] for r in rr for d in json.loads(r['messages'][2]['content'])['decisions']))
save('simulation_train.jsonl',rows)
save('relief_audit.jsonl',audit)
report=dict(fresh_determinations=len(fresh),training_cases=len(rows),new_cases=len(audit),combined=counts(rows),added=counts(rows[-len(audit):]),held_out_sha256=m['held_out_sha256'],corpus_sha256=m['corpus_sha256'],training_sha256=sha((out/'simulation_train.jsonl').read_bytes()))
(out/'manifest.json').write_text(json.dumps(report,indent=2))
(out/'README.md').write_text("""# JudgeSim V4 expanded training set
Use simulation_train.jsonl alone. It includes the 250-row wider version unchanged followed by the wider corpus additions. No oversampling. Audit row indices start at zero. Source offsets refer to the local cleaned full_text. The audit includes target evidence and must stay out of model inputs.
Verification covers the local judgment text. Citations are mentions from the same opinion, not independent reporter checks or leakage-free retrieval. Do not supply these oracle citations in evaluation. Role names and request summaries may also require extraction at inference time.
The fresh_determination audit flag covers remands, fresh hearings and reconsideration by courts or authorities. Pool 90 uses Dismissed as the broad denial category for rejection of the plaint against two employees. The remedy records the actual procedural result. Verdicts follow the current proceeding. Remands are specified in remedies. Where no reporter citation was selected the citation lists are empty.
Rebuild from the audit repository root with python scripts/judgesim_pilot/relief_v4.py using the original ledger and wider artifacts.
""")
art=Path('judge-simulation/artifacts')
with zipfile.ZipFile(art/'JudgeSim-V4-Relief.zip','w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(art/'JudgeSim-V4-Wider.zip') as prev:
 for p in out.iterdir():z.write(p,p.name)
 z.write(__file__,'relief_v4.py')
 for n in prev.namelist():
  if n.endswith(('.jsonl','.md','.json')) and n!='simulation_train.jsonl':z.writestr('prior/'+n,prev.read(n))
with zipfile.ZipFile(art/'JudgeSim-V4-Relief.zip') as z:
 assert z.testzip() is None and sha(z.read('simulation_train.jsonl'))==report['training_sha256']
print(report)
assert rows[:250]==read(old/'simulation_train.jsonl')
assert len({e['judgment_id'] for e in audit})==len(audit)
for e in audit:
 u,y=[json.loads(m['content']) for m in rows[e['row_index']]['messages'][1:]]
 for q,d in zip(u['requests'],y['decisions'],strict=True):
  assert all(q[key]==d[key] for key in ('id','requester','affected'))
  assert d['remedy'] not in u['facts']
print('missing citations',sum(not e['citations'] for e in audit))
