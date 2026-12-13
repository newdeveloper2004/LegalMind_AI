"""Source review overlay and common outcome scoring. Never edits frozen references."""
from collections import Counter
import csv
import json
import re
from hashlib import sha256
from zipfile import ZipFile
from score_rerank import packet
from score_diagnostics import DEST, DATA, index

# Position in the locked validation ID sequence. Override only the reviewed request.
CORRECT = {67:'dismissed',151:'dismissed',269:'dismissed',194:'allowed',
           259:'acquitted',209:'disposed with directions'}
REVIEW = {
    53:'FAO 59 dismissed, FAO 64 allowed. The prompt combines both.',
    105:'Consolidated service litigation. Cannot isolate CMA 42-K from the aggregate label.',
    237:'Presidential advisory reference has no winning applicant.',
    244:'Appeals 421-423 allowed, 19-K and petition 852 dismissed. One combined prompt.',
}
NOTES = {
    67:'Appeals 1590-92 and 1595-97 dismissed. Leave withdrawn and remaining petitions dismissed.',
    151:'Review petitions dismissed. Disposal applies to miscellaneous applications.',
    269:'Election appeal dismissed. General directions are separate.',
    194:'Bail of respondents recalled on successful appeal by complainant.',
    259:'Appeal 663 allowed and Abbasi acquitted. Appeal 747 concerns co-accused.',
    209:'Arrest declared illegal and petition disposed of.',
    13:'Execution objections allowed in FAO 141. FAO 155 separately dismissed.',
    43:'Civil appeal 1247 allowed. Other appeals dismissed.',
    76:'Revision allowed and trial decree upheld. The saved remand summary conflicts.',
    206:'Bail granted on pregnancy ground. Pregnancy is in the supplied facts.',
}
# Fresh consideration of an underlying proceeding is a distinct practical outcome.
RETURN = {7,9,22,38,45,62,68,70,78,88,91,98,103,116,136,153,154,170,195,196,205,208,227,239,253,255,260,261}
LABELS = {'allowed','dismissed','partly allowed','acquitted','disposed with directions'}
METHODS = ['v3','vote','classifier','combined']


def normalize(label, i):
    if label=='acquitted':
        return 'dismissed' if i in {4,238} else 'allowed'
    return {'bail granted':'allowed','bail refused':'dismissed','partly_allowed':'partly allowed',
            'bail cancelled':'allowed','order modified':'partly allowed'}.get(label,label)


def evidence(text,i):
    text=' '.join(text.split())
    pattern = {67:'1597/2006 are dismissed',151:'criminal review petitions are dismissed',
               269:'appeal being without merit',259:'663 of 2018 is allowed',
               53:'59/2019 is dismissed',244:'423 of 2018 are allowed',13:'141 of 2024 is allowed',
               43:'1247/2014 is allowed',44:'all three bail applications are admitted',
               105:'Maqsood Ahmed',237:'Presidential Reference',206:'release the petitioner on bail',
               32:'he is acquitted',143:'Adnan alias Chanda .appellant. is allowed',
               179:'acquitted of all',232:'allow the same by setting'}.get(i,
               r'(?:(?:is|are|hereby|stands?) (?:partly |partially )?(?:allowed|accepted|disposed of|set.aside)|remanded|admitted to bail|acquitted|directed to|allow it)')
    hits=list(re.finditer(pattern,text,re.I))
    pos=hits[-1].start() if hits else max(0,len(text)-420)
    return text[max(0,pos-210):pos+340]


def save(name,rows):
    with (DEST/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, results, lock = packet('rerank','rerank-v1','structured-v3-rerank')
    ids=[r['judgment_id'] for r in rows]
    assert sha256(chr(10).join(ids).encode()).hexdigest()=='496e97c9ab444528782449305fa61c0c5f50f756d376b4a553fd212c7001d5f8'
    docs=json.loads((DEST/'validation-source-review.json').read_bytes())
    with ZipFile(DEST/'diagnostics.zip') as z:
        gold={r['judgment_id']:r['reviewed_plan'] for r in map(json.loads,z.open('v3-validation-requests.jsonl')) if r['task']=='verdict'}
    audit=json.loads((DEST/'rerank-audit.json').read_bytes())
    predictor=json.loads((DEST/'cpu-predictor.json').read_bytes())
    test=index(DATA/'test_meta.jsonl')
    assert len(test)==284 and not test.keys() & set(ids)
    assert results.keys()==predictor.keys()==audit.keys()==set(ids)
    comparisons=[]
    errors=[]
    for i,row in enumerate(rows):
        jid=ids[i]
        assert docs[i]['judgment_id']==jid
        assert predictor[jid]['ids']==audit[jid]['ids'],jid
        decisions=json.loads(results[jid]['raw'])['dispositions']
        for j,(decision,entry) in enumerate(zip(decisions,gold[jid],strict=True)):
            assert decision['scope']==entry['scope'] and decision['current_request']==entry['current_request']
            old=entry['given_verdict']
            predicted=decision['verdict'].lower()
            revised=CORRECT.get(i,old)
            truth='unresolved'
            if old in LABELS and i not in REVIEW:
                truth='remanded' if i in RETURN else normalize(revised,i)
            item=dict(judgment_id=jid,scope=entry['scope'],request=entry['current_request'],
                      original=old,reviewed=revised,normalized=truth,v3_raw=predicted,
                      v3=normalize(predicted,i),**{m:normalize(predictor[jid][m],i) for m in METHODS[1:]})
            comparisons.append(item)
            if predicted=='dismissed' and old in LABELS-{'dismissed'}:
                status='reference correction' if truth=='dismissed' else ('needs split or review' if truth=='unresolved' else 'confirmed mismatch')
                errors.append(dict(**item,status=status,notes=NOTES.get(i,REVIEW.get(i,'')),
                                   remedy=decision['remedy'],facts=row['facts'],source=docs[i]['source_url'],
                                   order_context=evidence(docs[i]['full_text'],i)))
    assert len(errors)==114 and len(comparisons)==331
    save('false-dismissals.csv',errors)
    save('normalized-verdicts.csv',comparisons)
    print(Counter(e['status'] for e in errors),Counter(e['normalized'] for e in errors))
    print('original cases',len(set(e['judgment_id'] for e in errors)))
    print('all',Counter(r['normalized'] for r in comparisons))
    print('new errors',[r['judgment_id'] for r in comparisons if r['original']=='dismissed' and r['normalized']!='dismissed' and r['v3']=='dismissed'])
    scores={}
    for mode in ('shared','single','expanded'):
        sample=[r for r in comparisons if r['normalized']!='unresolved'
                and (mode=='expanded' or r['normalized']!='disposed with directions')
                and (mode!='single' or len(gold[r['judgment_id']])==1)]
        scores[mode]=dict(requests=len(sample),cases=len({r['judgment_id'] for r in sample}),
                          labels=Counter(r['normalized'] for r in sample))
        for m in METHODS:
            scores[mode][m]=dict(correct=sum(r[m]==r['normalized'] for r in sample),
                dismissed=sum(r[m]=='dismissed' for r in sample),
                false_dismissals=sum(r[m]=='dismissed' and r['normalized']!='dismissed' for r in sample),
                hits=Counter(r[m] for r in sample if r[m]==r['normalized']),
                unknown=sum(r[m]=='unknown' for r in sample))
        print(mode,scores[mode])
    (DEST/'predictor-comparison.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    main()
