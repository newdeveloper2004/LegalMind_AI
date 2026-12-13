"""Compare model variants on the frozen structured retrieval run."""
import json
from collections import Counter
from zipfile import ZipFile

from score_rerank import packet
from score_diagnostics import DEST, DATA, OUT, index, evaluate


def main():
    refs = index(OUT/'validation/references.jsonl')
    test = index(DATA/'test_meta.jsonl')
    assert len(test)==284 and len(refs)==273 and not test.keys() & refs.keys()
    audit = json.loads((DEST/'rerank-audit.json').read_bytes())
    assert refs.keys()==audit.keys()==index(DATA/'val_meta.jsonl').keys()
    for record in audit.values():
        assert not set(record['ids']) & (test.keys() | refs.keys())
        assert all(y < record['year'] for y in record['latest'])
    with ZipFile(DEST/'diagnostics.zip') as z:
        labels = {r['judgment_id']: r['reviewed_plan'] for r in map(json.loads,z.open('v3-validation-requests.jsonl'))
                  if r['task']=='verdict'}
    summary = {}
    for model, archive in [('structured-v3-rerank','rerank-v1'), ('base-instruct','rerank-models-v1'),
                           ('original-957','rerank-models-v1')]:
        rows, results, lock = packet('rerank',archive,model)
        assert results.keys()==refs.keys()==labels.keys()
        assert lock['requests_sha256']=='dcc8d6485699123baa9c687c6b477ab70b2d964f6389a2f4c59aa71251e7c6b9'
        details = evaluate(rows,results,refs)
        for d in details:
            d['confirmed'] = d['hit'] and (not d['separate_interest'] or d['affected_mention']=='mentioned')
        pairs = []
        for row in rows:
            jid = row['judgment_id']
            decisions = json.loads(results[jid]['raw'])['dispositions']
            for request, gold, decision in zip(row['reviewed_plan'],labels[jid],decisions,strict=True):
                assert all(request[k]==gold[k] for k in ('scope','current_request'))
                expected = gold['given_verdict']
                if expected in ('allowed','dismissed','partly allowed','acquitted','disposed with directions'):
                    pairs.append((expected,decision['verdict'].lower()))
        assert len(pairs)==305
        scores = dict(verdicts=sum(a==b for a,b in pairs), remedies=sum(d['confirmed'] for d in details),
                      scoped=sum(d['confirmed'] and d['scoped'] for d in details),
                      predicted=Counter(b for a,b in pairs), reference=Counter(a for a,b in pairs),
                      false_dismissals=sum(a!='dismissed' and b=='dismissed' for a,b in pairs),
                      correct_by_label=Counter(a for a,b in pairs if a==b))
        summary[model]=scores
        print(model,scores)
        (DEST/f'{model}-remedy-checks.jsonl').write_text(''.join(json.dumps(d)+chr(10) for d in details))
    (DEST/'structured-model-comparison.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
