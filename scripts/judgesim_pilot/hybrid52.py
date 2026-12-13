"""Offline hybrid experiment. Never pass references to check()."""
from pathlib import Path
import json,csv,collections,re,gzip,ast
p=Path('judge-simulation/artifacts/step957-v52-run')
def check(request,verdict,remedy):
 q=request.lower();t=remedy.lower().strip()
 def has(pattern):return bool(re.search(pattern,t))
 flags=[]
 if has(r'\bacquit\w*') and has(r'\b(?:convict(?:ed)? of|sentence (?:him|her|the)|confirm the sentence|imprisonment for)'):flags.append('mixed criminal orders')
 if has(r'dismiss.*reference.*confirm the sentence'):flags.append('reference conflict')
 if has(r'\b(?:subject to|provided that|conditional|on furnishing|on condition|upon furnishing|surety|guarantee)\b'):flags.append('check conditions')
 if re.findall(r'\w+',q)==re.findall(r'\w+',t) or t in ('post arrest bail','ad-interim pre-arrest bail'):flags.append('fragment or echo')
 if verdict=='remanded' and not has(r'remand|afresh|reconsider|remit|send back'):flags.append('missing return')
 if verdict=='disposed with directions' and not has(r'direct|shall|order to'):flags.append('missing direction')
 if verdict=='acquitted' and not has('acquit'):flags.append('check acquittal')
 denial=has(r'^(?:dismiss|reject|refuse|deny|decline|denied|the (?:appeal|petition|application) is dismissed)')
 grant=has(r'^(?:allow|grant|admit|set aside|quash|direct|restore|order the release|release|declare|remand)')
 if 'acquittal' in q or 'cancel' in q or 'confirmation' in q or 'enhance' in q:
  flags.append('check affected party')
 elif 'conviction' in q or q.startswith('seek bail') or 'arrest bail' in q:
  grant |= has(r'^acquit|admitted to bail|bail (?:is )?granted')
  denial |= has(r'bail (?:is )?(?:refused|denied)')
 if (verdict=='dismissed' and grant) or (verdict in ('allowed','remanded','acquitted') and denial):flags.append('polarity conflict')
 if has(r'\b(?:partly|partially|in part|to the extent|modified|reduced|commuted)\b'):flags.append('check partial relief')
 if not flags and not ((denial and verdict=='dismissed') or (grant and verdict=='allowed')):flags.append('unclear alignment')
 return '|'.join(flags)
def read(n):return list(csv.DictReader((p/(n+'.csv')).open(encoding='utf-8-sig')))
v=[x for x in read('component-v52-requests') if x['run']=='V3']
r=[x for x in read('two-requests') if x['arm']=='facts']
a=[x for x in read('two-actions') if x['arm']=='facts' and x['hit']=='False']
meta={x['judgment_id']:x for x in map(json.loads,open('output/finetune/judgesim/val_meta.jsonl','rb'))}

def save(name,rows):
 with (p/('hybrid-'+name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out=[];by=collections.defaultdict(list)
for x,y in zip(v,r,strict=True):
 assert (x['index'],x['id'],x['request'],x['scope'])==(y['index'],y['jid'],y['request'],y['scope'])
 verdict=x['pred_formal'];text=y['remedy']
 flags=check(x['request'],verdict,text)
 z=dict(id=x['id'],index=x['index'],scope=x['scope'],request=x['request'],verdict=verdict,remedy=text,review=flags,checked_remedy='' if flags else text,gold=y['gold'],extent={'allowed':'full','dismissed':'none','partly allowed':'partial'}.get(verdict,'?'),truth=y['truth_extent'])
 by[x['id']].append(z);out.append(z)
assert len(by)==273 and len(out)==331 and set(by)==set(meta)
save('requests',out)
checks=[];miss=[]
targets=json.loads((p.parent/'step957-v4-audit/arms-remedies.json').read_bytes())['C3']
it=iter(x for x in read('two-actions') if x['arm']=='facts')
for t in targets:
 linked=[by[t['judgment_id']][i] for i in t['indices']]
 for k in t['patterns']:
  if k in ('allow','dismiss','infructuous','moot_disposal'):continue
  x=next(it)
  assert (x['id'],x['pattern'],ast.literal_eval(x['text']))==(t['judgment_id'],k,[z['remedy'] for z in linked])
  d=dict(indices=[z["index"] for z in linked],id=x['id'],pattern=k,scope=t['requesters'],request=[z['request'] for z in linked],prediction=x['text'],verdict=[z['verdict'] for z in linked],review=[z['review'] for z in linked if z['review']],hit=x['hit']=='True')
  checks.append(d)
  if not d['hit']:miss.append(d)
assert len(checks)==123 and len(miss)==64 and next(it,None)==None
save('checks',checks)
stats={}
for name,rows,cc in [('raw',out,checks),('unflagged',[x for x in out if not x['review']],[x for x in checks if not x['review']])]:
 sc=[x for x in rows if x['gold']]
 stats[name]=dict(requests=len(rows),cases=len(set(x['id'] for x in rows)),formal=[sum(x['verdict']==x['gold'] for x in sc),len(sc)],proxy_extent=[sum(x['extent']==x['truth']!='?' for x in rows),sum(x['truth']!='?' for x in rows)],false_dismissals=sum(x['verdict']=='dismissed' and x['gold']!='dismissed' for x in sc),actions=[sum(x['hit'] for x in cc),len(cc)])
stats['flags']=collections.Counter(k for x in out for k in x['review'].split('|') if k)
print(stats)
fallback=[];joint=collections.Counter()
for c,x in zip(checks,[x for x in read('component-v52-actions') if x['run']=='V3'],strict=True):
 assert (c['id'],c['pattern'])==(x['id'],x['predicate'])
 use=bool(c['review'])
 c.update(fallback='V3' if use else 'V52',fallback_hit=x['hit']=='1' if use else c['hit'],v3_hit=x['hit']=='1',v3_text=x['text'])
 fallback.append(c['fallback_hit'])
 joint[use,c['hit'],x['hit']=='1']+=1
print(sum(fallback),joint)
save('checks',checks)
ids={x['id'] for x in miss}
orders={x['judgment_id']:x for x in map(json.loads,gzip.open('output/court_judgments/cleaned_judgments.jsonl.gz')) if x['judgment_id'] in ids}
cats=dict(R='Missing or wrong remand',W='Wrong disposition or remedy',O='Omitted operative detail',B='Incomplete or incorrect bail terms',C='Contradictory prediction',S='Scorer miss',T='Target mismatch')
notes="""R|decided afresh|Restores a prior order instead of rehearing the pending revision.
W|decrees are modified|Restores the family decrees instead of modifying payments and crediting amounts received.
O|judgments are set aside|Predicts reinstatement and back pay without identifying the judgments vacated.
W|Naseer is convicted|Naseer remains convicted with a revised 13-month sentence, not acquitted.
W|Afaq and Noor|Afaq remains convicted with a 15-month sentence despite predicted release.
W|Afaq and Noor|Noor-ud-din remains convicted with a 15-month sentence despite predicted release.
W|is set aside|Dismissal reverses the relief against the revenue order.
O|325000|Misses the reduced total pagri and preservation of remaining directions.
B|50,000|Predicts interim bail at 200,000 instead of 50,000 each with personal bonds.
R|remanded to the Border|Restores titles outright instead of committee inquiry and conditional restoration.
O|cross-examine DW|Document production omits the right to cross-examine DW.1.
W|applications are hereby dismissed|All fourteen predicted bail grants conflict with dismissal of the applications.
R|remanded to the learned Senior|Vacatur omits fresh adjudication of award objections by Senior Civil Judge.
R|remanded to respondent|Restores an order instead of sending the appeal back to respondent 1.
O|fresh Committee|Omits a new committee excluding original decision makers.
W|reduce the sentence|Dismissal ignores partial allowance and reduction to time served.
R|Gas Utility Court|Restoration to unrelated judgments replaces fresh Gas Utility Court proceedings.
O|Ordinance, 1960 is set|Blanket non-arrest direction misses detention order vacatur and two-day protection limited to petitioner 1.
R|remanded to the learned Trial|Vacates the award without the trial court rehearing.
R|remanded to the learned Consumer|Restores a suit without requiring Consumer Court reconsideration.
O|without lawful authority and are|Captures unlawfulness but omits the separate express vacatur.
W|modified and amended|Leave alone misses disposal and amendment of the High Court order.
W|hereby set aside|Orders attachment rather than leaving the application pending for merits determination.
W|modified accordingly|Restores a suit instead of modifying the inheritance decree for the mother's half share.
W|surety bond within|Repeats the challenged bank guarantee rather than substituting a local surety within 15 days.
W|not sustainable and set|Blanket acquittal misses limited section 7 reversal and concurrent life terms.
R|limited purpose|Invents a lesser conviction instead of limited remand to rewrite judgment.
W|judgments are set aside|Dismissal misses vacatur and four-month transition.
S|appellant is acquitted|Explicit acquit him and release for the correct appellant. Imperative missed by scorer.
B|confirm the ad interim|Names interim bail without confirming it.
R|shall be decided on merits|Vacatur omits revived PLA and merits decision.
R|question of jurisdiction|Restoration misses fresh jurisdiction-first hearing before respondent 2.
W|e-tickets are quashed|Dismissal misses quashing of tickets.
W|not maintainable is dismissed|Interim bail label conflicts with dismissal for non-maintainability.
R|remanded to the learned Addl|Routes to Special Court instead of a fresh order by the Chunian judge.
W|are also quashed|Orders FIR registration instead of quashing proceedings.
B|confirm the ad interim|Missing confirmation of existing July 2021 protection.
B|ten lacs|Bail heading alone omits admission and two sureties for the stated bond.
W|converted into compulsory|Reinstatement with back pay differs from compulsory retirement.
O|acquitted of all|Vacates conviction and sentence but leaves acquittal and release unstated.
R|remanded back to the learned Civil|Dismisses suit instead of Civil Judge rehearing within three months.
B|confirm the ad interim|Fails to confirm July 2023 pre-arrest protection.
W|confirm the ad interim|Warrant quashing is a different action from confirming bail.
R|remanded to the appellate|Dismissal misses appellate rehearing.
B|release the petitioner on bail|Heading alone misses release subject to 50,000 bond and one surety.
R|pending for decisions afresh|New grant misses revival of pending matters and interim arrangements.
W|set-aside the election|Validates election instead of setting it aside and directing a fresh election.
W|awarded to Abdul Aziz|Acquits Abdul Aziz despite surviving life imprisonment.
W|Muhammad Ahmad appellant|Acquits Muhammad Ahmad instead of substituting life for death.
W|Abdul Rasheed appellant|Acquits Abdul Rasheed instead of imposing ten-year terms.
W|death is not confirmed|Confirms death despite negative reference answer.
R|decided afresh|Vacatur omits revival and fresh decision on the application.
W|Appellant is acquitted|Civil decree restoration substituted for criminal acquittal and release.
B|hereby confirmed|Interim label misses confirmation on existing terms.
R|re-decided through fresh|Complaint registration misses fresh speaking order within 30 days.
W|is hereby set aside|Dismissal misses reversal of revision order and restoration of trial order.
C|he is acquitted|Explicit acquittal followed by incompatible imprisonment. Do not credit on wording alone.
W|impugned judgment is set aside|Blanket dismissal conflates successful appeals with dismissed connected matters.
W|is set-aside|Dismisses complaint instead of vacating magistrate order and continuing trial.
R|frame proper issue|Vacatur misses evidence and issue framing before executing court.
T|ordered to be acquitted|Hanif Abbasi was acquitted. Modification target inappropriate for this scope. Prediction captures acquittal.
R|back to the Board|Allots alternative land outright rather than returning to Board of Revenue.
W|from death to imprisonment|Acquits Farooq despite maintained conviction and life substitution.
W|NOT CONFIRMED|Confirms death despite express non-confirmation.""".splitlines()
audit=[]
for i,(d,n) in enumerate(zip(miss,notes,strict=True)):
 k,marker,note=n.split('|')
 o=orders[d['id']];s=' '.join(o['full_text'].split());pos=s.lower().rfind(marker.lower())
 assert pos>=0,marker
 audit.append(dict(number=i+1,category=cats[k],note=note,**d,evidence=s[max(0,pos-250):pos+330],source=o['source_url']))
stats.update(audit=collections.Counter(x['category'] for x in audit),fallback_hits=sum(fallback))
print(stats['audit'])
save('audit',audit)
stats['joint']={}
for method,key in [('V3','v3_hit'),('hybrid','hit'),('fallback','fallback_hit'),('two_stage','hit')]:
 scores=[]
 for c in checks:
  linked=[out[int(i)] for i in c['indices']]
  if all(z['gold'] for z in linked):
   scores.append(c[key] and all(z['gold']==(r[int(z['index'])]['label'] if method=='two_stage' else z['verdict']) for z in linked))
 stats['joint'][method]=[sum(scores),len(scores)]
print(stats['joint'])
(p/'hybrid-summary.json').write_text(json.dumps(stats,indent=2))