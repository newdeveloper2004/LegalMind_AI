import json,gzip,zipfile,re,collections
from pathlib import Path
art=Path('judge-simulation/artifacts')
audit=json.loads((art/'step957-scope-run/rerank-audit.json').read_bytes())
ids={k for r in audit.values() for k in r['ids']}
d={x['judgment_id']:x for x in map(json.loads,gzip.open('output/court_judgments/cleaned_judgments.jsonl.gz')) if x['judgment_id'] in ids}
train={x['judgment_id']:x['key_holding'] for x in map(json.loads,open('output/finetune/judgesim/train_meta.jsonl',encoding='utf8'))}

def clean(s):
 s=' '.join(s.split()).strip(' "“”‘’–-:()')
 s=re.sub(r'^(?:It is (?:a )?(?:well[- ]?)?(?:settled|established)(?: (?:principle|proposition|position))?(?: of)?(?: law)? that |The court held that |It is (?:pertinent|important) to note that )','',s,flags=re.I)
 if re.search(r"^(and |but |is |such |that |as such|in view|so |whether |can |they |thereafter|rather |secondly|also |has |of |for that |are |be )|\b(?:IESCO|NHA|CDA|FBR|PTCL|WAPDA|NADRA|PMDC|IHRA|KESC|OGRA|FPSC|NEPRA|SECP|NAB|FIA|applicants?|opponents?|Ltd|bank herein|viz|aforementioned|million|thousand|lacs?|acres?|yards?|land in question)\b",s,re.I):return
 if not 44<=len(s)<=340 or re.search(r'\d|[/@…;:]|\b(?:hereby|instant|present case|this case|above|herein|aforesaid|respondent|petitioner|appellant|impugned|counsel|said|learned|deceased|we|I|my|our|us|these|facts of|accordingly|therefore|he|she|his|her|Mr|Mst|Mrs|Rs|rupees|dated|district|village|address|plot|marla|kanal|arrived|filed by|order passed|case of|was|were|had|suits? (?:is|are) dismissed|appeal is|petition is|for the reasons|in hand|hereunder|aforementioned|directed|stands dismissed|petition stands|hereby|v\.|versus|supra)\b',s,re.I):return
 if not re.fullmatch(r"[a-zA-Z ,’'().\-]+[.]",s):return
 if re.search(r'\b[A-Z][a-z]+',re.sub(r'\b(?:Supreme Court|High Court|Civil Court|Constitution|Pakistan|Punjab|Court|Law|Government|State|Code|Act|Ordinance|Rules|Islamic|Islam|Muslim|Section|Article|Civil|Criminal|Procedure|Federal|Family|Penal|Justice|Evidence|Limitation|Specific|Relief|Tribunal|Revenue|Service|Authority|Election|Commission|Tax|Income|Companies|Police|Sales|Board|Judicial|Public|National|Provincial|District|Courts|Registration|Transfer|Property|Banking|Labour|Customs|West|Sindh)\b','',s)[1:]):return
 if re.search(r'\b(?:this|these|such projects|present|their lordships|petitioners|respondents|appellants|here|controversy|next question|question arises|has been raised|th|before me|reproduced|reproduce|discuss|reference may|reading of|argued|submitted|perusal|contended|in hand|they|hearing of|said|afore|noted above|below|ruled out|foregoing|under consideration|himself|now|hereinafter)\b',s,re.I):return
 if re.search('^[A-Z][a-z]+ (?:[A-Z][a-z]+ )?(?:is|has|was) ',s) and s.split()[0] not in ['Bail','Law','Evidence','Limitation','Delay','Registration','Jurisdiction','Justice','Tax','Time','Consent','Possession','Marriage','Service','Maintenance','Motive','Fraud','Ownership','Conviction','Specific','Dismissal','Arbitration','Prevention','Payment','Notice','Recovery','Admission','Absence','Suspicion','Acquittal','Prosecution','Liability','Compensation','Corroboration','Custody','Pension','Dower','Appeal','Confession','Intention','Proof','Death','Injunction','Review','Identification','Compliance','Execution','Exemption','Appointment','Promotion','Income','Mutation','Mere','Right','Incarceration']:return
 if not re.search(r'\b(?:may|shall|is|can|cannot|should|must|are|requires?|has|have|would|will|ought|does|do|constitutes?|applies)\b',s,re.I):return
 return s[0].upper()+s[1:]
out={}
for k in sorted(ids):
 t=d[k]['full_text']
 opts=[]
 for x in re.split(r'(?<=[.])\s+',t):
  s=clean(x)
  if s and re.search(r'\b(must|cannot|shall|should|ought|may|can|necessary|required|entitled|duty|burden|principle|mandatory|jurisdiction|right|liable|settled|legality)\b',s,re.I):
   opts.append(s)
 h=clean(train.get(k,''))
 if h or opts:
  out[k]=dict(text=h or max(opts,key=lambda s:(bool(re.search('must|cannot|should|burden|necessary',s)), -abs(145-len(s)))),source='holding' if h else 'text')
def stats():
 print(len(out),collections.Counter(len(set(r['ids'])&out.keys()) for r in audit.values()),collections.Counter(v['source'] for v in out.values()))

stats()
print([(k,r['ids']) for k,r in audit.items() if not set(r['ids'])&out.keys()])
(art/'step957-v4-audit/principles.json').write_text(json.dumps(out,indent=2))
