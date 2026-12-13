"""Paired comparison with identical reviewed requests and frozen remedy rules."""
import json
from hashlib import sha256
from zipfile import ZipFile

from score_diagnostics import DEST, DATA, OUT, index, evaluate


def packet(name, archive, model):
    with ZipFile(DEST/f'{name}.zip') as z:
        raw = z.read('v3-validation-requests.jsonl')
        lock = json.loads(z.read('inference-lock.json'))
        assert sha256(raw).hexdigest() == lock['requests_sha256']
    with ZipFile(DEST/f'{archive}.zip') as z:
        results = list(map(json.loads,z.open(model+'.jsonl')))
    assert all(r['requests_sha256']==lock['requests_sha256'] for r in results)
    assert len(results)==273
    return list(map(json.loads,raw.splitlines())), {r['judgment_id']:r for r in results}, lock


def main():
    refs = index(OUT/'validation/references.jsonl')
    test = index(DATA/'test_meta.jsonl')
    assert len(refs)==273 and len(test)==284 and not test.keys() & refs.keys()
    base, previous, old = packet('rag','precedents-v1','structured-v3-rag')
    rows, current, new = packet('rerank','rerank-v1','structured-v3-rerank')
    audit = json.loads((DEST/'rerank-audit.json').read_bytes())
    assert refs.keys()==audit.keys()==current.keys()==previous.keys()
    assert old['training_lock_sha256']==new['training_lock_sha256']
    for row, original in zip(rows,base,strict=True):
        record = audit[row['judgment_id']]
        assert len(set(record['ids']))==len(record['ids'])<=5
        assert all(y<record['year'] for y in record['latest'])
        assert not set(record['ids']) & (test.keys() | refs.keys())
        message = row['messages'][1]
        prefix = original['messages'][1]['content'].split('\n\nPRIOR JUDGMENTS')[0]
        assert message['content'].startswith(prefix)
        assert message['content'][len(prefix):].count('Facts passage: ')==len(record['ids'])
        message['content'] = original['messages'][1]['content']
        assert row==original
    before = evaluate(base,previous,refs)
    after = evaluate(rows,current,refs)
    def confirmed(d):
        return d['hit'] and (not d['separate_interest'] or d['affected_mention']=='mentioned')
    pairs = []
    for a,b in zip(before,after,strict=True):
        assert a['requesters']==b['requesters'] and a['judgment_id']==b['judgment_id']
        pairs.append(dict(judgment_id=a['judgment_id'],target=a['target_index'],scoped=a['scoped'],
                          expected=a['patterns'],before=confirmed(a),after=confirmed(b),
                          original=a['remedies'],rag=b['remedies']))
    summary = {}
    for key, group in [('all',pairs),('scoped',[p for p in pairs if p['scoped']])]:
        summary[key] = dict(targets=len(group),before=sum(p['before'] for p in group),
                            after=sum(p['after'] for p in group),
                            gains=sum(p['after'] and not p['before'] for p in group),
                            losses=sum(p['before'] and not p['after'] for p in group))
    # Verdict labels are opened only after inference for the exact-label diagnostic.
    with ZipFile(DEST/'diagnostics.zip') as z:
        labels = {r['judgment_id']: r['reviewed_plan'] for r in map(json.loads,z.open('v3-validation-requests.jsonl'))
                  if r['task']=='verdict'}
    for key, results in [('original',previous),('reranked',current)]:
        pairs_v = [(e['given_verdict'],d['verdict'].lower()) for jid, plan in labels.items()
                   for e,d in zip(plan,json.loads(results[jid]['raw'])['dispositions'],strict=True)
                   if e['given_verdict'] in ('allowed','dismissed','partly allowed','acquitted','disposed with directions')]
        summary[key] = dict(comparable=len(pairs_v),exact=sum(a==b for a,b in pairs_v),
                            dismissed=sum(b=='dismissed' for a,b in pairs_v))
    print(summary)
    (DEST/'rerank-comparison.json').write_text(json.dumps(summary,indent=2))
    (DEST/'rerank-pairs.jsonl').write_text(''.join(json.dumps(p)+chr(10) for p in pairs))


if __name__=='__main__':
    main()
