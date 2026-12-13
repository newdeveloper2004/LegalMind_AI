"""Prepare the paired V3 comparison from the frozen validation packet."""
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer

from score_request_first import DEST, DATA, WEB, index
from judge_sim.agents.precedent_agent import PrecedentRetrievalAgent
from judge_sim.agents.precedent_context import precedent_context
from judge_sim.agents.request_plan import focus
from judge_sim.ingest.metadata import normalise_citation
from judge_sim.retrieval.hybrid import HybridIndex
from judge_sim.schemas import CaseInput


def normalized(text):
    return re.sub('[^a-z0-9]', '', text.lower())


def safe_pool(search, held):
    docs = search.judgments
    assert held <= docs.keys()
    def fingerprints(doc):
        return {key for key in (doc.source_url, normalise_citation(doc.citation),
                                normalized(doc.case_name), sha256(normalized(doc.text).encode()).hexdigest()) if key}
    blocked = set().union(*(fingerprints(docs[k]) for k in held))
    # Similarity is for exclusion only. No held-out text enters a candidate or prompt.
    vectorizer = HashingVectorizer(ngram_range=(4,4), n_features=2**22, alternate_sign=False,
                                   binary=True, dtype=np.float32)
    held_vectors = vectorizer.transform(docs[k].text for k in sorted(held))
    candidates = [k for k,d in docs.items() if d.year and not fingerprints(d) & blocked]
    safe = set()
    for offset in range(0,len(candidates),128):
        keys = candidates[offset:offset+128]
        batch = vectorizer.transform(docs[k].text for k in keys)
        sim = (batch @ held_vectors.T).toarray().max(axis=1)
        safe.update(k for k,score in zip(keys,sim) if score < .65)
    return safe


def main():
    import torch
    torch.set_num_threads(3)
    cases = index(WEB/'website-cases.jsonl')
    test = index(DATA/'test_meta.jsonl').keys()
    assert len(test)==284 and len(cases)==273 and not test & cases.keys()
    assert cases.keys()==index(DATA/'val_meta.jsonl').keys()
    with ZipFile(DEST/'reviewed.zip') as z:
        lock = json.loads(z.read('inference-lock.json'))
        raw = z.read('v3-validation-requests.jsonl')
        assert sha256(raw).hexdigest()==lock['requests_sha256']
        rows = list(map(json.loads,raw.splitlines()))
        template = z.read('chat_template.jinja')
    assert len(rows)==273 and {r['judgment_id'] for r in rows}==cases.keys()
    with ZipFile(DEST.parent/'step957-v3-run/JudgeSim-Step957-V3-Train-Bundle.zip') as z:
        tokenizer = Tokenizer.from_str(z.read('checkpoint-957/tokenizer.json').decode())
    search = HybridIndex.load(DEST.parent/'kaggle-sbert/extracted/index')
    print('Loaded',search.embedder.name,flush=True)
    safe = safe_pool(search, cases.keys() | test)
    assert not safe & (cases.keys() | test)
    print('Eligible',len(safe),flush=True)
    chunk_ids = [cid for cid in search.store.ids if search.chunks[cid].doc_id in safe]
    search.bm25.fit(chunk_ids,[search.chunks[c].text for c in chunk_ids])
    vectors = search.store.matrix
    all_ids = search.store.ids
    original_weights = search.bm25.weights
    agent = PrecedentRetrievalAgent(search)
    audit = {}
    # Use documented lower bounds when catalog dates predate the proceeding.
    cutoffs = {k: search.judgments[k].year for k in cases}
    cutoffs.update({'SCP-1999-0314':2021, 'SCP-1999-0935':2013, 'SCP-2003-0125':2004})
    latest = {k:max([search.judgments[k].year] + [int(x) for x in
              re.findall(r'(?<!\d)20[012]\d(?!\d)',search.judgments[k].text)]) for k in safe}
    for year in sorted(set(cutoffs.values())):
        allowed = {k for k in safe if latest[k] < year}
        keep = [i for i,c in enumerate(all_ids) if search.chunks[c].doc_id in allowed]
        search.store.ids = [all_ids[i] for i in keep]
        search.store.matrix = vectors[keep]
        search.bm25.ids = search.store.ids
        positions = {cid:i for i,cid in enumerate(chunk_ids)}
        search.bm25.weights = original_weights.tocsr()[[positions[c] for c in search.store.ids]].tocsc()
        for row in rows:
            jid = row['judgment_id']
            if cutoffs[jid] != year:
                continue
            case = CaseInput.model_validate(cases[jid]['case'])
            assert case.facts==row['facts']
            cards = agent.run(case)
            assert all(c.doc_id in allowed for c in cards)
            context = precedent_context(cards)
            row['messages'][1]['content'] += context
            length = max(sum(len(tokenizer.encode(m['content']).ids) for m in row['messages'])
                         +len(tokenizer.encode(focus(entry)).ids)+65+row['max_tokens']
                         for entry in row['reviewed_plan'])
            audit[jid] = dict(year=year,latest=[latest[c.doc_id] for c in cards],ids=[c.doc_id for c in cards],tokens=length)
        print(year,len(audit),flush=True)
    assert audit.keys()==cases.keys()
    print(Counter(len(a['ids']) for a in audit.values()),max(a['tokens'] for a in audit.values()))
    (DEST/'rerank-audit.json').write_text(json.dumps(audit,indent=2))
    assert max(a['tokens'] for a in audit.values()) < 4096
    payload = b''.join(json.dumps(r,ensure_ascii=False).encode()+b'\n' for r in rows)
    lock.update(requests_sha256=sha256(payload).hexdigest(),rerank=True)
    with ZipFile(DEST/'rerank.zip','w',ZIP_DEFLATED) as z:
        z.writestr('v3-validation-requests.jsonl',payload)
        z.writestr('chat_template.jinja',template)
        z.writestr('inference-lock.json',json.dumps(lock))


if __name__=='__main__':
    main()
