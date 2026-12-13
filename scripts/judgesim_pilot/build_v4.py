"""Run from repository root with .venv-judge. Offline, no training."""
import json, hashlib, gzip, re, zipfile, collections, sys
from pathlib import Path
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0,'judge-simulation')
from judge_sim.agents.precedent_rank import ISSUES, STAGES

base=Path('output/finetune/judgesim')
old=base/'structured_v3'
out=base/'structured_v4'
art=Path('judge-simulation/artifacts')
corpus=Path('output/court_judgments/cleaned_judgments.jsonl.gz')
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return list(map(json.loads,p.open('rb')))
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def check(ok,msg):
    if not ok:raise ValueError(msg)
m=json.loads((old/'manifest.json').read_bytes())
for name,h in m['held_out_sha256'].items():
    check(sha((base/name).read_bytes())==h,name)
for name,h in m['sha256'].items():
    check(sha((old/name).read_bytes())==h,name)
check(sha(corpus.read_bytes())==m['corpus_sha256'],'corpus')
train,val,test=[{x['judgment_id'] for x in load(base/(s+'_meta.jsonl'))} for s in ('train','val','test')]
check((len(train),len(val),len(test))==(2901,273,284) and not (train&val or train&test or test&val),'split')
records={x['judgment_id']:x for x in load(old/'case_records.jsonl')}
check(records.keys()<=train,'nontraining source')
docs={x['judgment_id']:x for x in map(json.loads,gzip.open(corpus)) if x['judgment_id'] in records}
with zipfile.ZipFile(art/'step957-v3-run/JudgeSim-Step957-V3-Train-Bundle.zip') as z:
    tok=Tokenizer.from_str(z.read('checkpoint-957/tokenizer.json').decode())
def span(t,s):
    i=t.index(s)
    return [i,i+len(s)]
def sentence(t,start,end='.'):
    i=t.index(start)
    return t[i:t.index(end,i+len(start))+len(end)]
def before(s,end):return s[:s.index(end)].strip()
# Review annotations. Each tuple links a present request to its own dispositive
# clause. Joint applicants get separate entries but share the same source clause.
def reviewed(k,t,f,o):
    requests=[]; decisions=[]; citations=[]
    def cite(q):
        check(q in t,k+q)
        citations.append(q)
    def add(scope,who,affected,ask,why,label,effect,quote,details=()):
        check(quote in o and why in t and who in f and scope in f,k+' scope '+scope)
        for d in details:check(d in quote,k+d)
        i=len(requests)+1
        requests.append(dict(id=i,proceeding=scope,requester=who,affected=affected,current_request=ask))
        decisions.append(dict(id=i,reasoning=why,verdict=label,remedy=effect,operative_text=quote,order_only_details=list(details)))
    if k=='IHC-2017-0466':
        cite('Nand Kishore Vs. Shadi Ram (AIR 1926 Allahabad 457)')
        add('civil revision petition No.280/2016','Farrukh Nisar','Farrukh Nisar','Reverse refusal of leave to defend the recovery suit.',
            sentence(t,'In view of the above, I have no reason to fault','time barred.'),'Dismissed','Refusal of leave to defend stands.','civil revision petition No.280/2016 is dismissed')
        add('regular first appeal No.142/2016','Farrukh Nisar','Farrukh Nisar and Israr Ahmed','Overturn the recovery decree of 12.07.2016.',
            sentence(t,'Since impugned judgment decree','set aside.'),'Allowed','Set aside the decree passed during the stay and return the suit for a fresh decision.',
            sentence(o,'regular first appeal','no order as to costs.'),['remanded to the learned trial Court for a decision afresh','no order as to costs'])
    elif k=='IHC-2020-13112':
        cite('Nasrullah Khan Henjra Vs. Government of Pakistan (PLD 1994 SC 23)')
        why=sentence(t,'Since we intend to remand','provisions of the 1972 Act.')
        for who in ['Haroon-ur-Rashid','Talha Haroon']:
            add('No.225/2019',who,'Talha Haroon','Seek discharge of Talha Haroon instead of renewed extradition proceedings.',why,'Dismissed','No discharge. The enquiry remains pending for further evidence and an extradition-offence finding.',
                'I.C.A.No.225/2019 filed by the appellants is dismissed')
        add('No.224/2019','Federation of Pakistan','Talha Haroon','Challenge compulsory appearance of the investigator and cross-examination of affidavit makers.',
            sentence(t,'We find the observations of the learned Judge-in-Chambers','Superior Courts.'),'Partly allowed','Remove both mandatory appearance requirements. Further evidence may be admitted under section 9.',
            sentence(o,'I.C.A.No.224/2019','no order as to costs.'),['no order as to costs'])
    elif k=='IHC-2022-76870':
        cite('Sheqab Muhammad V. The State and others’ (2020 SCMR 1486)')
        for who in ['Atif Iltaf Malik','Aaqib Manzoor','Yasir Iltaf','Rameez Gul']:
            add('instant petition',who,who,'Pre-arrest bail in the cross version of FIR No. 1133.',
                sentence(t,'Furthermore, recoveries','commission of alleged offence,'),'Dismissed','Refuse pre-arrest bail and recall interim protection.',
                sentence(o,'In view of above','is recalled.'),['order dated 26.01.2022'])
    elif k=='LHC-2019-0981':
        cite('Shah Nawaz and others v. The State and another (2008 SCMR 1436)')
        add('instant petition','Mehboob','Mehboob','Post-arrest bail in FIR No.254 of 2018.',
            sentence(t,'Keeping in view that the petitioner was assigned','recording of evidence.'),'Allowed','Grant conditional post-arrest bail pending trial.',
            sentence(o,'The petition in hand','learned trial court.'),['Rs.500,000/-','two sureties, in the like amount'])
    elif k=='LHC-2021-3692':
        cite('Muhammad Yousaf v. Abdul Qayyum”(PLD 2016 Supreme Court 478)')
        add('Civil Revision','petitioner','parties to the damages suit','Challenge the appellate damages decree dated 07.04.2021.',
            sentence(t,'Finding of “malice”','“malicious prosecution”.'),'Allowed','Set aside the damages decree and remand for additional evidence and redetermination.',o,
            ['remanded to learned first Appellate Court','within three-months from the date of the receipt of the certified copy of this order'])
    elif k=='IHC-2025-211304':
        cite('Rana Mumtaz Ahmed Noon. v. Muhammad Javed Khan (1999 S C M R 1845)')
        add('Regular First Appeal','appellant','appellant and respondent No.2','Challenge the ex-parte recovery decree dated 24.10.2016.',
            sentence(t,'In light of the foregoing, this Court finds','findings of Trial Court.'),'Dismissed','Leave the ex-parte recovery decree of 24.10.2016 undisturbed.',o)
    elif k=='SCP-2021-1116':
        cite('Muhammad Rafiq Vs. State (1997 SCMR 412)')
        add('petition','petitioner','petitioner','Post-arrest bail in FIR No. 266.',
            sentence(t,'Even otherwise, the petitioner is a woman','Section 497 Cr.P.C.'),'Allowed','Convert to appeal, set aside refusal and grant conditional bail.',
            before(o,'JUDGE'),['Rs.10,00,000/-','one surety in the like amount'])
    elif k=='IHC-2022-102822':
        cite('Mst. Fatima Vs. Sardara (PLD 1956 Lahore 474)')
        add('instant application','Qasim Ali','Qasim Ali','Set aside the decree dated 20.07.2022 in R.F.A. No.486/2021.',
            sentence(t,'Since the applicant holds','as well as this Court.'),'Allowed','Set aside both decrees and remand to the trial court. Qasim Ali may apply to join as defendant.',o,['remanded to the learned Trial Court'])
    elif k=='IHC-2025-223726':
        cite('Tariq Pervez v. The State (1995 SCMR 1345)')
        add('Criminal Appeal','Inaam Rauf Abbasi','Inaam Rauf Abbasi','Challenge conviction by judgment of 26.02.2025.',
            sentence(t,'There is no independent eye-witness','not visible.'),'Allowed','Acquit on benefit of doubt. Release unless otherwise required, preserve case property and return personal articles if recovered.',o,['if not required in any other case'])
    elif k=='IHC-2019-2514':
        cite('Nasira Afridi Vs. Muhammad Akbar (2015 MLD 171)')
        add('writ petition','Yasin Khan','Yasin Khan and respondent No.3','Challenge dismissal of the rent appeal on 04.06.2018.',
            sentence(t,'The petitioner failed to bring on record any evidence','at any stage.'),'Dismissed','Leave the rent orders undisturbed without prejudicing future litigation in plenary jurisdiction.',o,['no order as to costs'])
    elif k=='IHC-2025-203281':
        cite('PLD 2019 SC 527 and 2021 SCMR 387')
        add('instant petition','petitioner','petitioner','Seek post-arrest bail in FIR No.485.',
            sentence(t,'There is no malafide or ill-will','section 497, Cr.P.C.'),'Dismissed','Refuse post-arrest bail without prejudicing the trial.',o)
    elif k=='IHC-2025-240076':
        cite('Federation of Pakistan vs. Shuja Sharif, (2023 SCMR 129)')
        add('writ petition','petitioner','petitioner and CDA','Require CDA to exchange the undeveloped plot for one in a developed sector.',
            sentence(t,'Denial of the petitioner’s request','exercise of discretion.'),'Allowed','CDA must exchange the plot for a developed plot and deliver possession.',o,['Sector I-8, Islamabad or in any other equivalent developed sector','within a period of one month from the receipt of copy of this judgment'])
    return requests,decisions,citations

def has(p,s):return re.search(p,s,re.I)
def tags(d,f):return {key for key,p in d.items() if has(r'\b(?:'+p+')',f)}
def find_reason(t):
    found=[]
    for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])|\n+',t[-3500:])[1:]:
        s=s.strip()
        if not 85<=len(s)<=650 or not s.endswith('.') or has(r'counsel|submits?|contend|argue|pleaded|learned advocate|according to|quoted|reported|supra|SCMR|PLD|versus|held that|“|”|"|hereby|is (?:allowed|dismissed)|we (?:allow|dismiss)|shall be|set aside|remand|disposed of',s):continue
        if has(r'\b(?:we|I|this court) (?:are |am |is |have )?(?:of the (?:view|opinion)|find|hold|consider|note|unable|cannot|convinced|observed|satisfied|not inclined)|\b(?:failed to|no (?:evidence|justification|infirmity|illegality|material|merit|reason|ground|occasion|jurisdiction)|cannot be|not sustainable|not maintainable|not been able|beyond reasonable doubt|further inquiry|prohibitory clause|benefit of doubt|without jurisdiction|not entitled|barred by limitation|not permissible)',s):
            found.append(s)
    return found[-1] if found else ''
def automatic(r,why,o):
    f=r['facts']; formal=r['order_target']['formal_orders']
    if len(formal)!=1 or not why:return 'needs individual scope or reasoning review'
    v=formal[0];q=v['quote']
    if q not in o or len(o)>1150 or has(r'\b(?:whereas|except|however|respectively|connected|petitions|appeals|applications|appellants|petitioners|applicants|co-petitioner|and others|appellant no|petitioner no|applicant no|both the|cross.appeal|cancellation of bail|cancel.{0,10}bail|recall of bail|on behalf of)\b',f+' '+o):return 'joint or ambiguous scope'
    if has(r'\b(?:judge|justice|approved for|announced|reporting)\b',o) or not o.endswith('.'):return 'check order boundaries'
    head=f.split('\n')[0]
    if len(head)<95 or head.endswith(('No.','Mr.','Rs.','Mst.')):
        head='\n'.join(f.split('\n')[:2])
    if len(head)<95 or len(head)>750 or not has(r'impugn|challenge|assail|seeks?|prayed|seeking|directed against|aggrieved|against (?:the )?(?:order|judgment)',head):return 'request not explicit'
    role='appellant' if has('appeal',v['scope']) else 'petitioner' if has('petition|revision',v['scope']) else 'applicant'
    if not has(r'\b'+role+r'\b',head) or not has(r'\b(?:petition|appeal|application|revision)\b',head):return 'unresolved requester'
    if has('bail',head) and not has(r'(?:petitioner|applicant).{0,90}(?:bail)',head):return 'unclear bail beneficiary'
    if has(r'withdraw|infructuous|partly|partially|to the extent|non.prosecution|default|not pressed',o):return 'qualified outcome'
    if v['verdict']=='Dismissed' and has('set.aside|acquitted|remanded|admitted to bail',o):return 'conflicting actions'
    if v['verdict']!='Dismissed' and not has(r'set.?aside|quash|remand|directed|acquitted|released|shall |admitted to bail|bail bond|restored|reinstated',o):return 'missing specific relief'
    if v['verdict']=='Dismissed' and len(o)<110 and not has(r'judgment|decree|bail|order dated',head):return 'unclear dismissal effect'
    return [dict(id=1,proceeding=v['scope'],requester=role,affected=role,current_request=head)], [dict(id=1,reasoning=why,verdict=v['verdict'],remedy=o,operative_text=q)], []
catalog={a['judgment_id']:a for a in load(old/'training_catalog.jsonl')}
pool={}; cases={}; review={k:'no screened V3 order' for k in train}
for k,r in records.items():
    t=docs[k]['full_text'];a,b=r['order_offsets'];f=r['facts'];o=r['court_order']
    check(sha(t.encode())==r['source_sha256'] and o==t[a:b].strip() and r['split']=='train',k)
    offsets=r['facts_excerpt_offsets']
    check(f=='\n'.join(t[i:j] for i,j in offsets) and all(j<=a for i,j in offsets),k)
    review[k]='missing facts or possible disclosure'
    if not f or has(r'\bhereby|(?:petition|appeal|application) (?:is|stands) (?:accepted|allowed|dismissed)|we (?:hold|find|direct|dismiss|allow)',f):continue
    why=find_reason(t[offsets[-1][1]:a])
    req,dec,cites=reviewed(k,t[:a],f,o)
    if why:pool[k]=why
    if not req:
        result=automatic(r,why,o)
        if isinstance(result,str):review[k]=result;continue
        req,dec,cites=result
    if any(x['reasoning'] in f or x['operative_text'] in f for x in dec):
        review[k]='target overlap';continue
    pool[k]=dec[0]['reasoning']
    cases[k]=(req,dec,cites)
print('eligible',len(cases),'precedent pool',len(pool),flush=True)
notes={
'IHC-2017-0466':'Effect of an appellate stay before communication to the subordinate court.',
'IHC-2020-13112':'Evidentiary basis of an extradition enquiry and further depositions on remand.',
'IHC-2022-76870':'Section 497 further inquiry in an alleged targeted assault.',
'LHC-2019-0981':'Individual role and bail eligibility despite the gravity of the allegation.',
'LHC-2021-3692':'Malice and lack of reasonable and probable cause require independent proof.',
'IHC-2025-211304':'Whether a plausible defence or triable issue supports leave to defend.',
'SCP-2021-1116':'Involvement in other cases alone does not justify refusing liberty.',
'IHC-2022-102822':'Notice and opportunity to be heard for a person affected by an order.',
'IHC-2025-223726':'Reasonable doubt and entitlement to acquittal.',
'IHC-2019-2514':'Proof of rent payment and the landlord-tenant relationship.',
'IHC-2025-203281':'Treatment of requests for leniency in robbery cases.',
'IHC-2025-240076':'Equality and differential treatment of similarly situated persons.'}

keys=sorted(pool)
facts=[records[k]['facts'] for k in keys]
matrix=TfidfVectorizer(stop_words='english',ngram_range=(1,2),sublinear_tf=True).fit_transform(facts)
sim=(matrix@matrix.T).toarray()
issues=[tags(ISSUES,f) for f in facts]
stages=[tags(STAGES,f) for f in facts]
def candidates(k):
    i=keys.index(k)
    hits=[]
    for j,p in enumerate(keys):
        if not 1900<docs[p]['year']<docs[k]['year'] or not .075<=sim[i,j]<.8:continue
        shared=issues[i]&issues[j]; post=stages[i]&stages[j]
        if not shared or not post:continue
        if ('bail' in issues[i])!=('bail' in issues[j]):continue
        if 'bail' in shared and not post&{'pre-arrest','post-arrest','cancellation'}:continue
        if 'cancellation' in stages[i]^stages[j]:continue
        if 'pre-arrest' in stages[i]^stages[j] and 'bail' in shared:continue
        if pool[p] in records[k]['facts'] or pool[p] in docs[k]['full_text']:continue
        hits.append((sim[i,j]+.07*len(shared)+.04*len(post),p,sorted(shared),sorted(post)))
    return [dict(source=p,year=docs[p]['year'],issue=issue,stage=stage,passage=pool[p]) for _,p,issue,stage in sorted(hits,reverse=True)[:5]]
def span_record(k,q):
    t=docs[k]['full_text']
    return dict(source=k,sha256=records[k]['source_sha256'],url=records[k]['source_url'],offsets=span(t,q),quote=q)
system=('Decide each current request separately. Return one decision per request ID with reasoning, verdict and remedy. Distinguish past rulings from the current result. Treat retrieved passages as analogies only.')
rows={'simulation_train':[],'candidates':[],'audit':[]}
for k,(req,dec,cites) in cases.items():
    r=records[k]
    hits=candidates(k)
    if not cites and not hits:
        review[k]='no close earlier authority';continue
    user=dict(facts=r['facts'],requests=req,analogies=[] if cites else hits)
    if cites:
        user['precedents']=[dict(citation=q,relevance=notes[k]) for q in cites]
        if k=='IHC-2017-0466':
            user['additional_fact']=sentence(docs[k]['full_text'],'Vide order dated 04.07.2016','were stayed.')
        if k=='IHC-2020-13112':
            user['facts']=before(user['facts'],'In this judgment, Haroon')
        for d in dec:
            d['requester']=req[d['id']-1]['requester']
            d['affected']=req[d['id']-1]['affected']
    target=dict(decisions=dec)
    if cites:
        target['decisions']=[{key:d[key] for key in ('id','requester','affected','reasoning','verdict','remedy')} for d in dec]
    if cites:target['authorities_in_judgment']=cites
    def messages():
        return [dict(role='system',content=system),dict(role='user',content=dump(user)),dict(role='assistant',content=dump(target))]
    def size():return sum(len(tok.encode(x['content']).ids) for x in messages())+48
    while size()>4096 and user['analogies']:user['analogies'].pop()
    if size()>4096 or not (cites or user['analogies']):
        review[k]='token budget';continue
    bucket='simulation_train' if cites else 'candidates'
    del review[k]
    rows[bucket].append(dict(messages=messages()))
    rows['audit'].append(dict(judgment_id=k,source_decisions=dec,file=bucket,line=len(rows[bucket]),tokens_estimate=size(),additional_fact=span_record(k,user['additional_fact']) if 'additional_fact' in user else None,
        facts_offsets=r['facts_excerpt_offsets'],order_offsets=r['order_offsets'],
        evidence=[span_record(k,q) for q in dict.fromkeys([v[field] for v in dec for field in ('reasoning','operative_text')]+cites)],
        retrieved=[span_record(x['source'],x['passage']) for x in user['analogies']]))
rows['review_queue']=[dict(judgment_id=k,reason=v,prior_flags=catalog[k]['review_reasons']) for k,v in sorted(review.items())]
print(collections.Counter(review.values()))
print({k:len(v) for k,v in rows.items()})
for a in rows['audit']:
    if a['file']=='simulation_train':print(a['judgment_id'],a['tokens_estimate'])

check(set(notes)=={a['judgment_id'] for a in rows['audit'] if a['file']=='simulation_train'},'reviewed record lost')
def draft(k,r):
    t=docs[k]['full_text'];a=r['order_offsets'][0]
    clauses=[v for v in r['order_target']['formal_orders'] if v['quote'] in r['court_order']]
    actions=[dict(kind=v['type'],text=v['quote']) for v in r['order_target']['operative_actions'] if v['quote'] in r['court_order']]
    requests=[s for s in r['facts'].splitlines() if has(r'seek|assail|impu[g]?n|prays?|prayed|challenge|directed against|aggrieved|filed (?:this|the instant)',s)][:3]
    citations=[]
    for hit in re.finditer(r'\b(?:PLD\s+((?:19|20)\d\d)\s+[A-Za-z. ]{2,22}\s+\d+|((?:19|20)\d\d)\s+(?:SCMR|CLC|MLD|YLR|CLD|PCrLJ|PLJ)\s+\d+)\b',t[:a]):
        if int(hit[1] or hit[2])>=docs[k]['year']:continue
        context=t[max(0,hit.start()-220):min(a,hit.end()+230)]
        if has(r'counsel|relied upon by|submits?|argue|contend',context):continue
        citations.append(dict(citation=hit[0],offsets=list(hit.span()),context=context))
    return dict(request_passages=requests,formal_clauses=clauses,action_passages=actions,
        unassigned_authorities=citations[-5:],analogies=candidates(k) if k in pool else [])
ledger=[]
for k,r in records.items():
    ledger.append(dict(draft=draft(k,r),judgment_id=k,source_sha256=r['source_sha256'],source_url=r['source_url'],
        facts=r['facts'],facts_offsets=r['facts_excerpt_offsets'],court_order=r['court_order'],order_offsets=r['order_offsets'],
        reason_candidate=span_record(k,pool[k]) if k in pool else None,
        status='reviewed' if k in notes else 'candidate' if k not in review else review[k]))
rows['source_ledger']=ledger
coverage={field:sum(bool(x['draft'][field]) for x in ledger) for field in ledger[0]['draft']}
coverage['reason_passages']=len(pool)
coverage['all_components']=sum(bool(x['reason_candidate'] and all(x['draft'][v] for v in ['request_passages','formal_clauses','action_passages']) and (x['draft']['unassigned_authorities'] or x['draft']['analogies'])) for x in ledger)
print(coverage)
verdicts=collections.Counter()
for entry in rows['audit']:
    k=entry['judgment_id']
    msgs=rows[entry['file']][entry['line']-1]['messages']
    x,y=[json.loads(v['content']) for v in msgs[1:]]
    check([v['id'] for v in x['requests']]==[v['id'] for v in y['decisions']],k)
    for d in entry['source_decisions']:
        check(d['operative_text'] in records[k]['court_order'] and d['reasoning'] in docs[k]['full_text'][:records[k]['order_offsets'][0]],k)
        if k in notes:
            verdicts[d['verdict']]+=1
            for detail in d['order_only_details']:
                check(detail.casefold() not in msgs[1]['content'].casefold(),k+detail)
    for e in entry['evidence']+entry['retrieved']:
        check(e['source'] in train and docs[e['source']]['full_text'][slice(*e['offsets'])]==e['quote'],k)
    for hit in x['analogies']:
        check(hit['source']!=k and hit['year']<docs[k]['year'],k)
check(len(review)+len(rows['audit'])==len(train),'accounting')
files={n+'.jsonl':''.join(dump(v)+'\n' for v in arr).encode() for n,arr in rows.items()}
files['README.md']=Path(__file__).with_name('structured_v4.md').read_bytes()
files['build_v4.py']=Path(__file__).read_bytes()
manifest=dict(ledger_coverage=coverage,training_inventory=len(train),validation=len(val),test=len(test),held_out_sha256=m['held_out_sha256'],
    corpus_sha256=m['corpus_sha256'],counts={n:len(a) for n,a in rows.items()},reviewed_verdicts=verdicts,
    review_reasons=collections.Counter(review.values()),sha256={n:sha(b) for n,b in files.items()})
files['manifest.json']=json.dumps(manifest,indent=2).encode()
out.mkdir(exist_ok=True)
for n,b in files.items():(out/n).write_bytes(b)
dest=art/'JudgeSim-Structured-V4.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
with zipfile.ZipFile(dest) as z:
    check(z.testzip() is None and all(z.read(n)==b for n,b in files.items()),'archive')
print(verdicts,dest)
