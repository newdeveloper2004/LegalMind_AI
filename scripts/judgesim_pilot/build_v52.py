"""Build V5.2 from frozen V5.1. No inference or training."""
import json,csv,hashlib,re,zipfile
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from action_vocab import GROUPS,ALIASES,VOCAB,canonical,score_decisions,metrics
base=Path('output/finetune/judgesim')
src=base/'structured_v5_1'
out=base/'structured_v5_2'
out.mkdir(exist_ok=True)
art=Path('judge-simulation/artifacts')
tok=Tokenizer.from_file(str(art/'step957-pilot/checkpoint-957/tokenizer.json'))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(f):
    return list(map(json.loads,(src/f).read_bytes().splitlines()))
def dump(o):
    return json.dumps(o,ensure_ascii=False,separators=(',',':'))
def save(f,items):
    (out/f).write_bytes(''.join(dump(x)+'\n' for x in items).encode())
m=json.loads((src/'manifest.json').read_bytes())
assert digest(src/'simulation_train.jsonl')=='8d2a741a13b25a3336302b331a9bbd1d929af584787634bf4fbb3965495acedc'
for f,h in m['sha256'].items():assert digest(src/f)==h
def lock():
    for f,h in m['held_out_sha256'].items():assert digest(base/f)==h
lock()
train,val,test=[{x['judgment_id'] for x in map(json.loads,(base/(n+'_meta.jsonl')).read_bytes().splitlines())} for n in ('train','val','test')]
assert len(val)==273 and len(test)==284 and not (train&(val|test) or val&test)
data=read('simulation_train.jsonl')
ledger=read('source_audit.jsonl')
assert len(data)==len(ledger)==len({e['judgment_id'] for e in ledger})==586
assert read('additions.jsonl')==data[535:]
old=Counter();new=Counter();audit=[];lookup={};total=Counter()
for i,(row,e) in enumerate(zip(data,ledger,strict=True)):
    assert e['line']==i+1 and e['judgment_id'] in train
    msgs=row['messages']
    msgs[0]['content']+=' Use a unique list of applicable operative_actions from '+', '.join(VOCAB)+'. Keep precise terms in remedy. A dismissal may still grant partial relief.'
    user=json.loads(msgs[1]['content'])
    answer=json.loads(msgs[2]['content'])
    for q,d in zip(user['requests'],answer['decisions'],strict=True):
        assert all(q[k]==d[k] for k in ('id','requester','affected'))
        tags=d['operative_actions']
        old.update(tags)
        simple=canonical(tags)
        actions=set(simple)
        remedy=d['remedy']
        if i==66:actions.discard('grant_bail')
        if i==33:actions.discard('refuse_bail')
        if i in (82,128,312):actions.discard('release');actions.add('financial_relief')
        if i==474 and d['id']==3:actions.discard('release');actions.add('property_relief')
        if i==86:actions={'grant_bail','require_security'}
        if i==472:actions.update(['remand','grant_bail','require_security'])
        if i in (41,137):actions.add('require_security')
        if i==137:actions.add('procedural_permission')
        if re.match(r'Convert (?:petition )?to appeal',remedy,re.I):
            actions.add('convert_to_appeal')
            if i in (317,326,334,336,355):actions.discard('modification')
        if 'grant_bail' in actions and re.search(r'\b(bonds?|surety|sureties|security)\b',remedy,re.I):
            actions.add('require_security')
        assert len(actions & {'grant_bail','refuse_bail','cancel_bail'})<=1
        d['operative_actions']=canonical(sorted(actions))
        new.update(actions)
        lookup[i+1,d['id']]=d
        audit.append(dict(line=i+1,judgment_id=e['judgment_id'],id=d['id'],original=tags,
                          mapped=simple,final=sorted(actions),corrected=actions!=set(simple),remedy=remedy))
    msgs[2]['content']=dump(answer)
    total.update(score_decisions(answer['decisions'],json.loads(msgs[2]['content'])['decisions']))
    lengths=[len(tok.encode(x['content'],add_special_tokens=False).ids) for x in msgs]
    e.update(token_upper=sum(lengths)+64,output_upper=lengths[-1]+16)
    assert e['token_upper']<=8192 and e['output_upper']<=2048
assert old.keys()==ALIASES.keys() and new.keys()==GROUPS.keys() and len(audit)==818
assert total['exact_actions']==818 and metrics(total)['micro_f1']==1
resolved=read('resolved_actions.jsonl')
for x in resolved:
    d=lookup[x['line'],x['id']]
    assert d['remedy']==x['remedy']
    x['actions']=d['operative_actions']
save('resolved_actions.jsonl',resolved)
save('simulation_train.jsonl',data)
save('source_audit.jsonl',ledger)
save('additions.jsonl',data[535:])
save('action_audit.jsonl',audit)
(out/'vocabulary.json').write_text(json.dumps(GROUPS,indent=2))
with (out/'mapping.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['original','occurrences','canonical','canonical_decisions'])
    for k in sorted(old):w.writerow([k,old[k],ALIASES[k],new[ALIASES[k]]])
files=['simulation_train.jsonl','additions.jsonl','source_audit.jsonl','action_audit.jsonl','resolved_actions.jsonl','mapping.csv','vocabulary.json']
report=dict(judgments=len(data),requests=len(audit),old_tags=len(old),new_tags=len(new),
            old_assignments=old.total(),assignments=new.total(),corrected=sum(x['corrected'] for x in audit),
            collapsed=sum(len(x['original'])-len(x['mapped']) for x in audit),
            max_output=max(e['output_upper'] for e in ledger),max_total=max(e['token_upper'] for e in ledger),
            held_out_sha256=m['held_out_sha256'],actions=new,sha256={f:digest(out/f) for f in files})
(out/'manifest.json').write_text(json.dumps(report,indent=2))
lock()
print({k:v for k,v in report.items() if not isinstance(v,dict)},new)

(out/'README.md').write_text("""# JudgeSim V5.2

Use simulation_train.jsonl alone. Additions contains the same final 51 judgments. Audit and resolved files contain answers and must stay offline. The V5.1 source ledger, request order, facts, verdicts, extent, reasons and remedies are preserved. Mapping.csv lists each former tag, its frequency, and its canonical family. Counts in the last column are global and must not be summed. Action audit gives the exact before, mapped and final sets per request. Corrected means a targeted edit beyond synonym merging, including explicit bond conditions. These are editorial categories, not a new legal review of every source.

A family records the action type. Keep grounds, recipients, statutory terms, dates and amounts in the remedy. For example, threshold_dismissal covers jurisdiction and time bars. Remand sends a matter back, while reconsider asks an authority to review a decision. Release concerns persons. Financial relief includes payment of benefits. Preserve, restore and set_aside remain distinct. Multiple actions may concern different orders in one decision. A partial outcome can accompany dismissal. The system prompt enumerates the 33 training families. The scorer reserves convict separately for checks absent from the legacy training vocabulary.

Run from the project root with the judge environment. Use scripts/judgesim_pilot/build_v52.py to regenerate, score_components.py for saved V3/V4 runs and test_v52.py for regression checks. Legacy output uses component-v52-* filenames. Its detailed text predicates are preserved under family rollups. Sparse references do not support full-set precision. In particular, the 123 validation checks and the 123 original training tags are distinct counts.

For complete structured labels use python scripts/judgesim_pilot/action_vocab.py gold.jsonl predictions.jsonl. Both files need one object per judgment with judgment_id and decisions, using the assistant response schema. It aligns judgment and request IDs, checks party strings, deduplicates family aliases, rejects unknown tags, and reports micro precision, recall, F1 and exact set accuracy. Extent excludes undetermined gold. This measures categories only. It cannot establish that deadlines, destinations or reasoning are correct. Do not use training data as validation gold. Scores on self comparison are software checks only.
""",encoding='utf8')
dest=art/'JudgeSim-Structured-V5.2.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files+['manifest.json','README.md']:z.write(out/f,f)
    for f in ['build_v52','action_vocab','score_components','test_v52']:
        z.write(Path(__file__).with_name(f+'.py'),'scripts/judgesim_pilot/'+f+'.py')
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(f)).hexdigest()==v for f,v in report['sha256'].items())
    for oldrow,newrow in zip(read('simulation_train.jsonl'),map(json.loads,z.read('simulation_train.jsonl').splitlines()),strict=True):
        assert oldrow['messages'][1]==newrow['messages'][1]
        oldy,newy=[json.loads(row['messages'][2]['content']) for row in [oldrow,newrow]]
        for y in [oldy,newy]:
            for dec in y['decisions']:del dec['operative_actions']
        assert oldy==newy
lock()
print('verified',dest)
