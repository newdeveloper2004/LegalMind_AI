"""Evaluate a remedy against the initiating request and the affected interest separately."""
import json
import re
from hashlib import sha256
from zipfile import ZipFile
from prepare_diagnostics import ARMS
from score_request_first import DATA, DEST, OUT, index, expression, actions, CONTRADICTS

# Validation packet position -> target -> required reviewed request indices.
# Multiple indices mean every named member must receive the action.
LINKS = {
    13:[[0]], 43:[[0,1,3]], 48:[[0]], 51:[[0],[0]], 81:[[0]],
    123:[[0]],135:[[0]],136:[[0,1],[2]],143:[[0]],154:[[0]],
    161:[[0]],165:[[1]],173:[[0]],179:[[0]],243:[[0]],246:[[0]],
}
AFFECTED = {
    (7,0):"Respondents' revision", (46,0):"Respondents' pre-arrest bail",
    (51,1):"Respondent 1's cross-examination right", (62,0):"Respondents' objections",
    (68,0):"Respondent 4's appeal", (154,0):"Javed Aslam's departmental appeal",
    (267,1):"Acquitted respondents including Anwar-ul-Hassan",
}


def linked_targets(position, targets, plan):
    links = LINKS.get(position)
    if links is None:
        if len(targets) == 1:
            links = [list(range(len(plan)))]
        else:
            assert len(targets) == len(plan)
            links = [[n] for n in range(len(plan))]
    for number, (target, members) in enumerate(zip(targets, links, strict=True)):
        if not target['remedy_patterns']:
            continue
        requesters = [plan[n]['scope'] for n in members]
        interest = AFFECTED.get((position,number),target['scope'])
        if interest == 'Current request':
            interest = ' / '.join(requesters)
        yield dict(target_index=number, requesters=requesters, affected_interest=interest,
                   patterns=target['remedy_patterns'], scoped=bool(target['scope_pattern']),
                   indices=members, separate_interest=(position,number) in AFFECTED)


def matches(text, patterns):
    # A grant embedded in a cancellation identifies the earlier order.
    text = re.sub(r"\bbail\s+(?:previously\s+)?granted\s+to\s+([^.;]{1,75}?)\s+"
                  r"(?=(?:is|was|stands)\s+(?:hereby\s+)?(?:cancelled|canceled|recalled|revoked)\b)",
                  r"bail of \1 ", text, flags=re.I)
    if 'cancel_bail' in patterns and re.search(r'\b(?:not|never)\s+(?:be\s+)?cancel(?:led|ed)?\b', text, re.I):
        return False
    return all(expression(p).search(text) and not (CONTRADICTS.get(p,set()) & actions(text))
               for p in patterns)


def evaluate(inputs, predictions, refs):
    details = []
    for i, row in enumerate(inputs):
        jid = row['judgment_id']
        plan = row['reviewed_plan']
        result = predictions[jid]
        assert result['finish_reason'] == 'stop', (jid,result['finish_reason'])
        decisions = json.loads(result['raw'])['dispositions']
        for request, decision in zip(plan, decisions, strict=True):
            assert all(request[k] == decision[k] for k in ('scope','current_request'))
        for link in linked_targets(i,refs[jid]['proceedings'],plan):
            remedies = [decisions[n]['remedy'] for n in link['indices']]
            status = affected_status((i,link["target_index"]), " ".join(remedies))
            details.append(dict(affected_mention=status, judgment_id=jid, **link, remedies=remedies,
                                hit=status != 'check attribution' and all(matches(s,link['patterns']) for s in remedies)))
    assert len(details) == 234 and sum(d['scoped'] for d in details) == 42
    return details

# Explicit party references are audited separately from action matches. Silence is unresolved.
MENTIONS = {
    (7,0): (r'respondent',r"petitioner.s revision"),
    (46,0): (r'respondent|accused',r'ismail|petitioner'),
    (51,1): (r'respondent|adnan',r'omar|petitioner'),
    (62,0): (r'respondent|ogdcl',r'ayan|appellant'),
    (68,0): (r'respondent (?:no\.? ?)?4|hpsap|halal products',r"maggo.s appeal"),
    (154,0): (r'javed|respondent (?:no\.? ?)?1',r"authority.s appeal"),
    (267,1): (r'anwar|respondent|acquitted accused',r'acquit mushtaq'),
}


def affected_status(index_key, text):
    if index_key not in MENTIONS:
        return 'not separately audited'
    positive, negative = MENTIONS[index_key]
    if re.search(negative, text, re.I):
        return 'check attribution'
    return 'mentioned' if re.search(positive, text, re.I) else 'unspecified'


def main():
    refs = index(OUT/'validation/references.jsonl')
    tests = index(DATA/'test_meta.jsonl').keys()
    assert len(tests)==284 and not tests & refs.keys()
    assert len(refs)==273 and refs.keys()==index(DATA/'val_meta.jsonl').keys()
    summary = {}
    for bundle, archive, arms in [
        ('reviewed','reviewed-plan-v1-paired-predictions',('scope_simulation',)),
        ('diagnostics','four-arms-v1',ARMS),
    ]:
        with ZipFile(DEST/f'{bundle}.zip') as z:
            raw = z.read('v3-validation-requests.jsonl')
            digest = sha256(raw).hexdigest()
            assert digest == json.loads(z.read('inference-lock.json'))['requests_sha256']
            inputs = list(map(json.loads,raw.splitlines()))
        with ZipFile(DEST/f'{archive}.zip') as z:
            results = list(map(json.loads,z.open('structured-v3.jsonl')))
        assert len(results)==len(inputs)==273*len(arms)
        assert all(r['requests_sha256']==digest for r in results)
        for arm in arms:
            rows = [r for r in inputs if r['task']==arm]
            ids = [r['judgment_id'] for r in rows]
            assert sha256(chr(10).join(ids).encode()).hexdigest() == '496e97c9ab444528782449305fa61c0c5f50f756d376b4a553fd212c7001d5f8'
            predictions = {r['judgment_id']:r for r in results if r['task']==arm}
            assert predictions.keys()==refs.keys()
            if arm=='scope_simulation':
                original = rows
            else:
                for row, base in zip(rows,original,strict=True):
                    assert [{k:e[k] for k in ('scope','current_request')} for e in row['reviewed_plan']] == base['reviewed_plan']
                    if arm=='facts':
                        assert row['messages'][1]['content'].split('STATUTE EXCERPTS:')[1]==base['messages'][1]['content'].split('STATUTE EXCERPTS:')[1]
                    if arm=='statutes':
                        assert row['facts']==base['facts']
            detail = evaluate(rows,predictions,refs)
            if arm=='scope_simulation':
                baseline = detail
            scores = dict(cases=len(rows), requests=sum(len(r['reviewed_plan']) for r in rows),
                          hits=sum(d['hit'] for d in detail),
                          scoped=sum(d['scoped'] and d['hit'] for d in detail),
                          separate=sum(d['separate_interest'] and d['hit'] for d in detail),
                          gains=sum(d['hit'] and not b['hit'] for d,b in zip(detail,baseline)),
                          losses=sum(b['hit'] and not d['hit'] for d,b in zip(detail,baseline)))
            scores['confirmed_hits'] = sum(d['hit'] and (not d['separate_interest'] or d['affected_mention']=='mentioned') for d in detail)
            scores['confirmed_scoped'] = sum(d['scoped'] and d['hit'] and (not d['separate_interest'] or d['affected_mention']=='mentioned') for d in detail)
            if arm == 'verdict':
                pairs = [(entry['given_verdict'],decision['verdict'].lower())
                         for row in rows for entry,decision in zip(row['reviewed_plan'],
                             json.loads(predictions[row['judgment_id']]['raw'])['dispositions'],strict=True)]
                labels = {'allowed','dismissed','partly allowed','acquitted','disposed with directions'}
                scores['comparable_labels'] = sum(a in labels for a,b in pairs)
                scores['exact_labels'] = sum(a in labels and a==b for a,b in pairs)
                scores['opposite_labels'] = sum({a,b}=={'allowed','dismissed'} for a,b in pairs)
            print(arm,scores)
            summary[arm] = scores
            (DEST/f'diagnostic-{arm}.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in detail),encoding='utf8')
    (DEST/'four-arm-scores.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
