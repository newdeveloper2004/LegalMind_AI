import json,collections,re
from pathlib import Path
base=Path('output/finetune/judgesim')
def read(n):return list(map(json.loads,(base/n).open('rb')))
s=read('structured_v4_civil_split/simulation_train.jsonl')
r=read('structured_v3/case_records.jsonl')
C=collections.Counter
import zipfile

ds=[d for x in s for d in json.loads(x['messages'][2]['content'])['decisions']]
import gzip,hashlib
tr,va,te=[{x['judgment_id'] for x in read(k+'_meta.jsonl')} for k in ('train','val','test')]
docs={x['judgment_id']:x for x in map(json.loads,gzip.open('output/court_judgments/cleaned_judgments.jsonl.gz')) if x['judgment_id'] in tr}
text={k:d['full_text'] for k,d in docs.items()}
def norm(t):return ' '.join(t.split())
from collections import defaultdict
index=defaultdict(set)
for k,t in text.items():
 for m in re.finditer(r'\w+',t[:12000]):
  if len(m[0])>7:index[m[0]].add(k)
def identify(f):
 w=sorted({m for m in re.findall(r'\w+',f[:500]) if index.get(m)},key=lambda w:len(index[w]))
 return [k for k in (index[w[0]] if w else tr) if all(norm(l) in norm(text[k]) for l in f.splitlines())]
ids=[identify(json.loads(x['messages'][1]['content'])['facts']) for x in s]
for i,k in [(162,'IHC-2022-72185'),(319,'IHC-2022-87378')]:
 if not ids[i]:ids[i]=[k]
assert all(len(x)==1 for x in ids)
used={x[0] for x in ids}

from tokenizers import Tokenizer
art=Path('judge-simulation/artifacts')
tok=Tokenizer.from_file(str(art/'step957-pilot/checkpoint-957/tokenizer.json'))
def sha(b):return hashlib.sha256(b).hexdigest()
m=json.loads((base/'structured_v4_civil_split/manifest.json').read_bytes())
assert sha((base/'structured_v4_civil_split/simulation_train.jsonl').read_bytes())==m['training_sha256']
assert len(used)==497 and len(va)==273 and len(te)==284 and not tr&(va|te) and not va&te
for n,h in m['held_out_sha256'].items():assert sha((base/n).read_bytes())==h
out=base/'structured_v5';out.mkdir(exist_ok=True)
rr=[x for x in r if x['judgment_id'] not in used and len(x['order_target']['formal_orders'])==1]
notes="""36|Challenge the Full Bench grievance ruling|Neither NIRC stage decided the grievance on its merits.|Set aside the Full Bench order. Remand to the NIRC Member to decide the grievance on merits.
91|Challenge the ex parte decree and related orders|A fresh order proceeding ex parte was needed before hearing arguments.|Set aside the ex parte orders and decree. Remand to the trial court and permit an application for leave to defend.
325|Challenge denial of financing costs and recovery against other respondents|The principal award and dismissal against respondents 1 to 8 stand. The denial of cost of funds against the remaining respondents requires correction.|Set aside only the denial of cost of funds against respondents 9 to 13. Direct the Banking Court to determine that cost after hearing the parties.
459|Review the civil court order on arbitration|The civil court must determine the scope of its jurisdiction under section 8 in light of the agreed arbitration clause.|Set aside the order and remand to the civil court for a fresh jurisdiction decision.
232|Challenge rejection of the suit and dismissal on appeal|The lower courts misread the record and erred in exercising jurisdiction.|Set aside both decisions. Remand for issues to be framed and a merits hearing for both sides.
478|Review rejection of the procurement grievance|The appellate authority failed to address the objection that the petitioner was denied a hearing.|Set aside both decisions. Remand to a properly constituted grievance committee for a reasoned decision after hearing the petitioner and successful contractor.
749|Challenge acceptance of the cancellation report|The magistrate must give those concerned notice and an opportunity to be heard.|Set aside the magistrate’s order. Remand to the investigating agency for a fresh report under section 173.
44|Review the specific performance decree|The court retained specific performance subject to an additional payment to equalize the consideration.|Maintain the decree but modify the payment obligation. Require the respondent to deposit an additional amount with the trial court.
31|Challenge the assessment notice|The notice did not justify immediate interference. Error and prejudice to revenue must be considered first.|Direct respondent 5 to determine the statutory threshold before considering merits.
223|Seek implementation of wheat pricing protections|Wheat is a staple and the court considered production costs and the statutory framework.|Direct respondents 3 and 4 to implement the 2024 Act consistently with its purpose and the Constitution.
236|Seek foreign sentencing records and review of transferred sentences|The Ministry needs the complete foreign judicial record before determining sentence compatibility.|Direct the Ministry of Interior to treat the petition as a representation, obtain the Sri Lankan records and assess compatibility. Refer incompatible sentences to the competent court.
376|Challenge the establishment of stone crushing units|An effective alternative remedy is available before the authorities.|Direct petitioners to approach the authorities and require lawful redress.
442|Challenge university appointments|Immediate repatriation would disrupt university operations and students’ studies.|Direct the Government to comply with the KEMU Act in future appointments and transfers.
612|Seek quashing of the FIR|Scrutiny of the evidence belongs to the criminal court rather than constitutional proceedings.|Direct petitioners to apply under section 265-K to the Special Judge if advised.
621|Seek relief against enforcement officials|The governing Act provides complaint and representation procedures.|Direct the petitioner to pursue the statutory remedies under the Punjab Enforcement and Regulation Act.
636|Challenge passport blacklisting|Delay can defeat the purpose of the remedy and warrants timely consideration of the pending application.|Direct respondent 3 to decide the application under the rules and report compliance.
708|Seek recovery of the children|Custody requires a Guardian Court decision with interim arrangements protecting access to the children.|Direct the petitioner to approach the Guardian Court for expedited decision. Allow interim access and conditional Sunday visits with separate accommodation. Require permission for travel outside Pakistan.
817|Seek access to the Scouts office|The closure interfered with fundamental rights without a reasoned justification.|Direct the Chief Commissioner to investigate responsibility, resolve the matter and report the findings.
11|Review official accommodation allotments|The departmental orders and consolidated judgments cannot resolve individual entitlements without hearings.|Set aside the prior decisions. Remand to the Secretary Administration for individual hearings. Permit interim retention subject to decision.
157|Challenge constituency delimitation|Population variation beyond the permissible threshold requires reasons.|Direct referral to the Election Commission to check variation and explain any excess.
530|Challenge the maintenance order|The children remain entitled to maintenance from respondent 1 pending resolution.|Modify the appellate order and direct the Family Court to expedite the existing remand and report compliance.
57|Review the criminal court order|The judge failed to follow the applicable procedure or apply judicial judgment.|Set aside the order. Remand to the trial court for a reasoned decision following proper procedure.
105|Challenge the Election Tribunal order|The objection overlooked the express challenge to the election of respondents 1 and 7.|Set aside the order. Remand to the Election Tribunal for fresh decision.
200|Challenge revenue orders|The parties must be heard on their contentions and the relevant record.|Set aside the challenged Board orders and remand to the Member Board of Revenue Punjab for fresh decision on merits.
434|Challenge revenue determinations|Failure to exercise jurisdiction prejudiced the petitioner and requires examination of the revenue record.|Set aside the orders. Remand to the District Collector Multan for personal inquiry and a fresh independent decision.
499|Seek review of the customs appeal decision|The parties require a proper hearing on the merits of the specified appeal.|Set aside the judgment as to the challenged appeal and remand to the Appellate Tribunal for fresh hearing.
650|Challenge the consumer damages decisions|The damages claims require evidence of the alleged loss and expenses.|Set aside the challenged decisions. Remand to the Consumer Court to take evidence and decide damages.
787|Challenge the revenue selection orders|The selection must comply with the land revenue rules and applicable cutoff.|Set aside the orders. Remand to respondent 1 to consider timely candidates after hearing the parties.
806|Challenge the Tribunal ruling in the customs reference|The infirmity in determining the dispute warrants interference in reference jurisdiction.|Set aside the judgment and remand to the Tribunal for fresh decision after hearing all concerned.
254|Challenge recovery decree and refusal of leave to defend|The defence must be tested through issues and evidence.|Set aside the decree and refusal of leave. Grant leave to defend and remand to the Banking Court for issues and evidence.
678|Challenge dismissal of the recovery appeal|The appellate court relied on assumptions without examining the evidence.|Set aside the appellate decision. Remand to the appellate court to evaluate evidence and give reasons.
818|Challenge the banking decree|The Banking Court gave insufficient time to produce evidence.|Set aside the decree. Remand to Banking Court-IV Lahore for another opportunity to produce evidence.
552|Challenge the statutory corrigendum|The disputed change was never accepted by Parliament through the legislative process.|Declare the corrigendum without lawful authority or legal effect.
700|Challenge FIA access to protected taxpayer records|The notices exceeded the agency’s mandate insofar as they bypassed required approval.|Invalidate only unauthorized access. Exclude protected information, return originals and prohibit retention of copies. Preserve lawful investigation subject to approval requirements."""
start={36:'Through instant writ',91:'Through F.A.O.',325:'This Regular First Appeal',459:'Instant civil Revision',232:'This civil revision',678:'This judgment will decide civil',818:'Through this appeal, the Appellants',700:'This consolidated judgment'}
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def spans(t,f):
 a=[]
 for l in f.splitlines():
  if not l.strip():continue
  match=re.search(r'\s+'.join(map(re.escape,l.split())),t)
  assert match,l[:70]
  a.append(match.span())
 return a
system='Predict the current court disposition from pre-decision material. Distinguish earlier rulings. Return JSON decisions in request order with id, requester, affected, reasoning, formal_verdict, relief_extent, operative_actions and remedy. Use full, partial, none or undetermined for relief on the request. A remand is an action. Do not invent deadlines, amounts or conditions.'
data=[];ledger=[];seen=set();grams=[]
def acts(t,v):
 tags=[]
 for a,pat in {
 'set_aside':r'\b(set aside|vacate|quash|invalidate|annul)\b',
 'remand':r'(?:^|[.;] |and )remand\b|send back|return (?:the )?(?:case|matter|appeal)|decide .*afresh|resume trial',
 'acquit':r'\bacquit\b','grant_bail':r'(?:grant|confirm|extend|admit).{0,45}bail',
 'refuse_bail':r'(?:refuse|dismiss|decline|reject|deny).{0,45}bail',
 'cancel_bail':r'(?:cancel|recall|revoke).{0,35}bail',
 'modification':r'\b(modify|reduce|convert (?!to appeal)|substitute|enhance|commute|replace)\b',
 'preserve':r'\b(maintain|preserve|uphold|affirm|leave intact|leave undisturbed)\b',
 'restore':r'\brestore\b','direction':r'\b(direct|require|expedite|order payment)\b',
 'release':r'\brelease\b'}.items():
  if re.search(pat,t,re.I):tags.append(a)
 if 'cancel_bail' in tags and re.search('may cancel bail',t,re.I):tags.remove('cancel_bail')
 if re.search(r'leave .{1,80}(intact|undisturbed)',t,re.I):tags.append('preserve')
 if re.search('^extend .*pension',t,re.I):tags.append('extend_benefits')
 if re.search('^declare .*without lawful authority',t,re.I):tags.append('invalidate')
 if re.search('^expunge',t,re.I):tags.append('expunge')
 if re.search('^refuse enhancement',t,re.I):tags.append('refuse_enhancement')
 if 'bail remains refused' in t.lower():tags.append('refuse_bail')
 if re.search(r'(decline leave|existing bail continues)',t,re.I) and 'refuse_bail' in tags:tags.remove('refuse_bail')
 return list(dict.fromkeys(tags)) or ['other']
def add(k,u,dd,order=None,span=None):
 t=text[k]
 assert k in tr and k not in seen
 fs=spans(t,u['facts'])
 if span:assert max(b for a,b in fs)<span[0],k
 w=re.findall(r'\w+',u['facts'].lower())
 gr=set(zip(*(w[i:] for i in range(7))))
 if len(data)>=497:
  assert not any(len(gr&g)>.5*min(len(gr),len(g)) for g in grams),k
 grams.append(gr);seen.add(k)
 target=[]
 for q,d in zip(u['requests'],dd,strict=True):
  assert all(q[n]==d[n] for n in ('id','requester','affected'))
  v=d['verdict'];rem=d['remedy']
  assert rem and d['reasoning'] and rem not in u['facts'] and d['reasoning'] not in u['facts']
  target.append(dict(id=d['id'],requester=d['requester'],affected=d['affected'],reasoning=d['reasoning'],formal_verdict=v,relief_extent={'Allowed':'full','Dismissed':'none','Partly allowed':'partial'}.get(v,'undetermined'),operative_actions=acts(rem,v),remedy=rem))
 msg=[dict(role='system',content=system),dict(role='user',content=dump(dict(facts=u['facts'],requests=u['requests']))),dict(role='assistant',content=dump(dict(decisions=target)))]
 lens=[len(tok.encode(x['content'],add_special_tokens=False).ids) for x in msg]
 assert sum(lens)+64<=8192 and lens[-1]+16<=2048,(k,lens)
 data.append(dict(messages=msg))
 ledger.append(dict(line=len(data),judgment_id=k,source=docs[k]['source_url'],sha256=sha(t.encode()),facts_offsets=fs,order_offsets=span,order=order,origin='additional' if span else 'civil_split',token_upper=sum(lens)+64,output_upper=lens[-1]+16))
archive=zipfile.ZipFile(art/'JudgeSim-V4-Civil-Split.zip')
anchors={x['judgment_id']:x['order_offsets'] for x in r}
for n in archive.namelist():
 if 'audit' in n:
  for a in map(json.loads,archive.open(n)):
   if a.get('order_offsets'):anchors[a['judgment_id']]=a['order_offsets']
for (k,),x in zip(ids,s,strict=True):
 u,y=[json.loads(m['content']) for m in x['messages'][1:]]
 add(k,u,y['decisions'])
 if k in anchors:
  l,h=anchors[k];ledger[-1].update(order_offsets=[l,h],order=text[k][l:h])
 else:raise ValueError(k)
for note in notes.splitlines():
 i,request,why,rem=note.split('|');i=int(i);x=rr[i];k=x['judgment_id'];t=text[k];l,h=x['order_offsets']
 assert norm(t[l:h])==norm(x['court_order'])
 f=x['facts']
 if i in start:
  st=norm(t).index(start[i]);f=norm(t)[st:st+(3100 if i==700 else 1450)]
  f=f[:f.rfind('. ')+1]
 assert len(f)>260,(k,len(f))
 v=x['order_target']['formal_orders'][0]['verdict']
 role='Appellants' if i in (91,650,818) else 'Appellant' if i in (325,105,254) else 'Applicants' if i in (11,157,236,376,612,650,530) else 'Applicant' if i in (499,806) else 'Petitioner'
 if i==700:role='Abdullah Zulfiqar'
 proc=x['order_target']['formal_orders'][0]['scope']
 qs=[];dd=[]
 def one(name,p,req,reason,verdict,remedy):
  fields=dict(id=len(qs)+1,requester=name,affected=name)
  qs.append(dict(**fields,proceeding=p,current_request=req))
  dd.append(dict(**fields,reasoning=reason,verdict=verdict,remedy=remedy))
 one(role,proc,request,why,v,rem)
 if i==700:
  one('Mir Badshah Khan Wazir','Writ Petition No. 46449/2024',request,'No infringement of a personal legal right was established.','Dismissed','Dismiss for lack of standing.')
 if i in (44,552,700,254,57,11):l-=550
 add(k,dict(facts=f,requests=qs),dd,t[l:h],[l,h])
for k,phrase,req,reason,remedy in [
('SCP-2016-0055','In this appeal with the leave','Review the return of appeals concerning two decrees','The two decrees require separate appellate forums.','Set aside the return concerning the decree in favour of the respondent. Return the other decree sheet for a fresh District Judge appeal with delay to be considered on merits.'),
('SCP-2019-0113','Being in the service of Pakistan Army','Challenge the decree for specific performance','Specific performance is discretionary even where lawful. The separate plots and inheritance interests require distinct treatment.','Modify the judgment. Allocate plot 57/1 to the appellant and plot 57/2 to respondent 1. Allocate half the commercial interest to respondent 1 and half to the heirs of respondent 2, including respondent 1 in the inheritance.'),
('SCP-2015-0240','These Appeals by leave','Review company jurisdiction in the connected appeals','The company court may record oral and documentary evidence to resolve disputed facts.','Set aside the Division Bench judgment. Modify the Company Judge order so the judge decides rectification and winding up instead of an inspector.'),
('SCP-2017-0864','Charged for the murder','Challenge conviction and capital sentence','The eyewitness account is supported by recovery and medical evidence. The circumstances justify conviction but not capital punishment.','Maintain conviction and compensation. Reduce death to life imprisonment with statutory custody credit and apply the default imprisonment term.')]:
 t=text[k];u=norm(t);st=u.index(phrase);f=u[st:st+2250];f=f[:f.rfind('. ')+1]
 assert len(f)>500 and 'partly allowed' in norm(t[-2500:]).lower()
 fields=dict(id=1,requester='Appellants' if k in ('SCP-2016-0055','SCP-2015-0240') else 'Appellant',affected='Parties to the appeal')
 add(k,dict(facts=f,requests=[dict(**fields,proceeding='Civil appeals' if k=='SCP-2015-0240' else 'Appeal',current_request=req)]),[dict(**fields,reasoning=reason,verdict='Partly allowed',remedy=remedy)],t[-2500:],[len(t)-2500,len(t)])
print(len(data),max(x['token_upper'] for x in ledger),max(x['output_upper'] for x in ledger))

def save(name,obj): (out/name).write_text(''.join(dump(x)+'\n' for x in obj),encoding='utf8')
def counts(arr):
 d=[y for x in arr for y in json.loads(x['messages'][2]['content'])['decisions']]
 return dict(judgments=len(arr),requests=len(d),formal=C(x['formal_verdict'] for x in d),extent=C(x['relief_extent'] for x in d),actions=C(a for x in d for a in x['operative_actions']))
for x,e in zip(data,ledger,strict=True):
 t=text[e['judgment_id']];l,h=e['order_offsets']
 assert 0<=l<h<=len(t) and t[l:h]==e['order'] and e['order'].strip()
 e['reason_context']=t[max(0,l-1500):l]
 e['overlap']=max(b for a,b in e['facts_offsets'])>l
 if e['overlap']:print('overlap',e['line'])
save('simulation_train.jsonl',data);save('source_audit.jsonl',ledger)
save('additions.jsonl',data[497:])
print(counts(data),counts(data[497:]))
for i,row in enumerate(data):
 for d in json.loads(row['messages'][2]['content'])['decisions']:
  if 'remand' in d['operative_actions'] and re.search('without remand|no remand|remand order|remand and restore',d['remedy'],re.I):print(i,d['remedy'][:120])

assert not any(e['overlap'] for e in ledger)
assert len(seen)==len(data)==535
for n,h in m['held_out_sha256'].items():assert sha((base/n).read_bytes())==h
(out/'README.md').write_text("""# JudgeSim component prediction V5

Use simulation_train.jsonl alone. Each row is one historical judgment. Additions is a subset. Never concatenate the files. Source audit contains answers and must stay offline. Character offsets use the original cleaned full_text, end exclusive. The order window can include surrounding passages. For inherited cases see the V4 civil split archive for earlier review notes. Source checking is against the cleaned corpus, not independent PDF authentication.

The user message provides source fact excerpts and editorial requests. Outcome-selected citations and unverified statute links are omitted. No final orders are supplied as context. The response has one decisions entry per request. Read formal_verdict as the reviewed request disposition, not necessarily the court's literal closing words. Use remedy for the action scorer. Existing V3/V4 readers require a field adapter for this schema. V5 is a dataset, not a deployed model.

Extent follows the component scorer convention for the current procedural request. Full allowance may only secure a new hearing. Directions and infructuous orders are undetermined, not denials. Action tags are rule-derived indices of the remedy prose. Other means unclassified. They are neither exhaustive nor independently adjudicated. Do not train a strict action classifier from those tags without further review. New party roles can be collective and affected defaults to the requester where interests are not separately annotated. Reasons are editorial summaries or source quotes and can depend on findings outside the prompt. Some inherited targets include exact order terms unavailable before decision. Treat those as historical reconstruction, not known inputs or mandatory predictions.

Rows 1–497 are migrated reviews. Rows 498–535 are new. Rebuild with scripts/judgesim_pilot/build_v5.py from the repository root with the judge environment. Length checks use the local step 957 tokenizer and margins of 64 total and 16 response tokens. Recheck after any chat template change. Validation and test files are used only for ID exclusion and integrity checks. Related litigation across different IDs remains possible.
""",encoding='utf8')
files=['simulation_train.jsonl','source_audit.jsonl','additions.jsonl','README.md']
manifest=dict(all=counts(data),new=counts(data[497:]),held_out_sha256=m['held_out_sha256'],max_output_with_margin=max(x['output_upper'] for x in ledger),max_total_with_margin=max(x['token_upper'] for x in ledger),sha256={f:sha((out/f).read_bytes()) for f in files})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
dest=art/'JudgeSim-Structured-V5.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files+['manifest.json']:z.write(out/f,f)
 z.write(__file__,'build_v5.py')
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None and all(sha(z.read(f))==manifest['sha256'][f] for f in files)
 assert list(map(json.loads,z.read('simulation_train.jsonl').splitlines()))==data
print('verified',dest.stat().st_size)
