import json,csv
from pathlib import Path
p=Path('judge-simulation/artifacts/step957-v4-audit')
import zipfile,collections,re
rows=list(csv.DictReader((p/'arms-requests.csv').open(encoding='utf-8-sig')))
runs={n:[x for x in rows if x['run']==n] for n in ['A3','B3','C3','D3','C4']}
c=runs['C3']
idx=[i for i,x in enumerate(c) if x['truth'] in ('remanded','partly allowed','disposed with directions') and x['hit']=='False']
z=zipfile.ZipFile(p/'C-input.zip')
q=list(map(json.loads,z.open('v3-validation-requests.jsonl')))
g=list(csv.DictReader((p.parent/'step957-scope-run/normalized-verdicts.csv').open(encoding='utf-8-sig')))
t=zipfile.ZipFile(next((p.parent/'step957-v3-run').glob('*Train*.zip')))
docs=json.loads((p.parent/'step957-scope-run/validation-source-review.json').read_bytes())
train=[d for r in map(json.loads,t.open('train.jsonl')) for d in json.loads(r['messages'][-1]['content']) .get('dispositions',[])]
raw=[d for r in map(json.loads,zipfile.ZipFile(p/'C-paired.zip').open('structured-v3.jsonl')) for o in r['outputs'] for d in json.loads(o['raw'])['dispositions']]
def principles(i):return [a['relevance'] for a in json.loads(q[int(c[i]['case'])]['native'][0][1][1]['content'])['precedents']]

notes=dict(line.split('|',1) for line in """10|Tariff petition restored to regulator for decision. Dismissal leaves rejection intact.
25|Territorial jurisdiction resolved through disposal with observations. Flat dismissal omits the forum.
26|Court adopts Commissioner directions from earlier judgment. Separate incorporated directions from explicit return.
44|Suit restored before trial court. B3 missed too, D3 recovered verdict.
58|Conditional Border Area Committee review with alternative outcomes. Dismissal loses both branches.
91|Objections returned to Senior Civil Judge. Dismissal omits reconsideration.
97|Requires fresh decision of respondent 4 appeal. Restoring denial decides merits instead.
100|Partial appeal relief replaced by complete acquittal.
107|Gas Utility Court must decide merits. Invented payment within 30 days.
119|Trial court to decide afresh. Dismissal omits renewed proceedings.
122|Reconsider matter afresh escapes regex. Agency must submit fresh s173 report. Prompt names Muhammad Asif while scope and source name Khalil ur Rehman.
129|Compensation changed with ancillary relief preserved. Predicted remand.
130|Consumer Court to decide merits. Dismissal omits referral.
131|Posting orders set aside with limits. Dismissal grants nothing.
132|Prior order amended on disposal. Review boundary between modification and directions. Dismissal misses both.
135|Decide application afresh escapes regex. Correct lower forum and renewed decision despite Allowed label.
147|Inheritance shares modified. Dismissal omits apportionment.
148|Referral to Additional Commissioner replaced with new notice.
151|Generic disposal omits partial relief on amendments.
160|Surety condition amended with 15 days to comply. Model orders reconsideration.
164|Trial court directed to examine competence first. Dismissal omits procedural step.
170|Limited rewrite on existing record within two months. Facts describe incident only. Acquittal unsupported.
171|Same limited rewrite for second appellant. Incident summary lacks judgment defects.
190|Succession proceedings disposed with directions. Direct certificate issuance overstates relief.
191|PLA restored for merits. A3 and B3 got remand before principles added.
192|Authority to reconsider jurisdiction first. Operative text conflicts with trailing dismissal editorial line.
193|Connected implementation petition. Check whether shared remand applies separately to requester.
211|Fresh order by Additional Sessions Judge required. Trial direction insufficient. A3 and B3 got remand.
220|Removal converted to compulsory retirement. Reinstatement wrong. Port and Army statutes unrelated to judicial officer.
241|Limited set-aside and reconsideration replaced with direct remission credit.
251|Appellate court to decide afresh. Dismissal omits restored appeal.
256|Remaining petitions require merits decisions. Bare set-aside omits next step.
257|Arrest declared illegal. Bail release differs. Check declaratory disposal versus mandatory direction.
259|Refer appointments to Commission for review. Model cancels appointments outright.
270|Individual sentence changes lost to acquittal. Incident summary lacks sentence analysis.
271|Second appellant also acquitted by model instead of individual sentencing relief.
272|Third appellant also acquitted by model instead of individual sentencing relief.
274|Partial sentence relief replaced by acquittal.
278|Restored proceedings for fresh decision. Dismissal omits restoration.
290|Reconsideration recognized but ACE substitutes for Special Judge. Wrong forum even with relaxed scoring.
304|Disposal based on counsel statement. Prompt describes initial winding-up request.
306|Executing court to frame issues and record evidence. Money remittance alone is not the remand.
314|New arbitration reference. Check category for replacement arbitrator versus judicial remand.
315|Allowed and returned to Board of Revenue. Set-aside alone incomplete.""".splitlines())
assert set(map(int,notes))==set(idx)
out=[]
for i in idx:
 x=c[i];j=int(x['case']);doc=docs[j]
 assert doc['judgment_id']==x['judgment_id']==g[i]['judgment_id']==q[j]['judgment_id']
 k=sum(a['case']==x['case'] for a in c[:i])
 prompt=q[j]['native'][k][0][1]['content']
 out.append(dict(index=i,id=x['judgment_id'],scope=x['scope'],request=x['request'],formal=g[i]['reviewed'],target=x['truth'],raw=raw[i]['verdict'],**{n:a[i]['pred'] for n,a in runs.items()},review=notes[str(i)],remedy=x['remedy'],reason=x['reason'],source=doc['source_url'],source_tail=' '.join(doc['full_text'].split())[-2500:],prompt=prompt))
with (p/'C3-44-audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print(len(out),len(set(a['id'] for a in out)),collections.Counter(g[i]['reviewed'] for i in idx if c[i]['truth']=='remanded'))
print(sum('reasoning' in d for d in train),sum(len(principles(i)) for i in {x['id']:x['index'] for x in out}.values()))
