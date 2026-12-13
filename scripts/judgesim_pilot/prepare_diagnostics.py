"""Validation-only interventions on a fixed reviewed request plan."""
import json
from copy import deepcopy
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED

from score_request_first import DATA, DEST, OUT, index

ARMS = ('facts', 'statutes', 'verdict', 'order')
# Positions are zero-based in the hash-locked validation packet. Separate connected matters.
VERDICTS = {
    7:'allowed', 12:'dismissed', 13:'dismissed|allowed', 19:'allowed',
    25:'allowed', 37:'allowed', 39:'abated|negative', 43:'dismissed|dismissed|allowed|dismissed',
    46:'allowed', 49:'disposed without adjudicating merits', 51:'allowed', 62:'allowed',
    64:'allowed', 65:'allowed', 68:'allowed', 70:'partly allowed',
    72:'allowed except review 296/2020 with divided votes', 76:'allowed',
    81:'allowed|dismissed|negative', 112:'allowed', 115:'partly allowed', 119:'partly allowed',
    136:'allowed|allowed|infructuous', 143:'allowed|negative|dismissed',
    154:'disposed with directions', 165:'pending|dismissed', 173:'allowed|dismissed',
    178:'partly allowed|infructuous', 179:'allowed|infructuous', 180:'dismissed|infructuous',
    183:'dismissed|infructuous', 207:'pending after preliminary decision',
    222:'partly allowed|partly allowed|partly allowed|negative',
    239:'allowed', 246:'allowed|dismissed', 255:'allowed|infructuous',
    264:'against applicant', 265:'questions answered in negative', 267:'dismissed|dismissed|negative',
}
for position in (48,123,135,161,243):
    VERDICTS[position] = 'allowed|negative'


def prepare():
    refs = index(OUT / 'validation/references.jsonl')
    test = index(DATA / 'test_meta.jsonl')
    with ZipFile(DEST / 'reviewed.zip') as source:
        lock = json.loads(source.read('inference-lock.json'))
        raw = source.read('v3-validation-requests.jsonl')
        assert sha256(raw).hexdigest() == lock['requests_sha256']
        rows = list(map(json.loads, raw.splitlines()))
        template = source.read('chat_template.jinja')
    ids = [r['judgment_id'] for r in rows]
    assert sha256(chr(10).join(ids).encode()).hexdigest() == '496e97c9ab444528782449305fa61c0c5f50f756d376b4a553fd212c7001d5f8'
    assert len(test) == 284 and not set(ids) & test.keys()
    assert set(ids) == refs.keys() == index(DATA / 'val_meta.jsonl').keys()
    docs = json.loads((DEST/'validation-source-review.json').read_bytes())
    with ZipFile(DEST.parent/'step957-validation-ablation/ablation-inference.zip') as archive:
        extra = {arm:{r['judgment_id']:r['messages'][1]['content']
                      for r in map(json.loads, archive.open(f'validation-{arm}.jsonl'))}
                 for arm in ARMS[:2]}
    output = []
    sep = '\n\nSTATUTE EXCERPTS:\n'
    for arm in ARMS:
        changed = 0
        for i, original in enumerate(rows):
            row = deepcopy(original)
            jid = ids[i]
            row['task'] = arm
            user = row['messages'][1]
            before, law = user['content'].split(sep)
            ref = refs[jid]
            if arm == 'facts':
                facts = extra[arm][jid].split(sep)[0].removeprefix('CASE FACTS:\n')
                row['facts'] = facts
                user['content'] = 'CASE FACTS AND PROCEDURAL HISTORY:\n' + facts + sep + law
            elif arm == 'statutes':
                excerpts = extra[arm][jid].split(sep)[1].removesuffix('\n\nDecide the case.')
                user['content'] = before + sep + excerpts + '\n\nDecide the current request.'
            elif arm == 'verdict':
                labels = VERDICTS.get(i)
                if labels is None:
                    labels, = ref['proceedings'][0]['formal_verdicts']
                values = labels.split('|')
                if len(values) == 1:
                    values *= len(row['reviewed_plan'])
                for entry, value in zip(row['reviewed_plan'], values, strict=True):
                    entry['given_verdict'] = value
                user['content'] += '\nTreat given_verdict as binding for this proceeding. Infer its remedy.'
            else:
                assert docs[i]['judgment_id'] == jid
                order = ref['order_evidence']
                if i in (118,239):
                    text = ' '.join(docs[i]['full_text'].split())
                    pos = text.lower().rindex('petition is, therefore, dismissed' if i==118 else 'second cancellation report')
                    order = text[pos-950:pos+1650]
                row['messages'][0]['content'] = ('Extract the operative decision for the specified request from this Pakistani court order. '
                    'Ignore procedural history. Return JSON with applicable_law empty and one disposition. '
                    'Keep exact remedy terms, conditions, deadlines, order changes and remand forum. Use Insufficient evidence if absent.')
                row['facts'] = order
                user['content'] = 'COURT ORDER EXCERPT:\n' + order
            changed += user != original['messages'][1]
            output.append(row)
        print(arm, changed, 'changed prompts')
    payload = b''.join(json.dumps(r,ensure_ascii=False).encode()+b'\n' for r in output)
    lock.update(requests_sha256=sha256(payload).hexdigest(),task_counts={k:273 for k in ARMS})
    with ZipFile(DEST/'diagnostics.zip','w',ZIP_DEFLATED) as z:
        z.writestr('v3-validation-requests.jsonl',payload)
        z.writestr('inference-lock.json',json.dumps(lock))
        z.writestr('chat_template.jinja',template)
    print(lock['requests_sha256'])


if __name__ == '__main__':
    prepare()
