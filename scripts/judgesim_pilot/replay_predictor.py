"""Replay frozen retrieval and fit the existing CPU predictor by historical cutoff."""
from prepare_rag import safe_pool, DEST, DATA, WEB, index, HybridIndex, PrecedentRetrievalAgent, CaseInput
from judge_sim.prediction.outcome import OutcomePredictor, LABELS
import json
import re
import torch
from collections import Counter

torch.set_num_threads(3)
cases = index(WEB/'website-cases.jsonl')
test = index(DATA/'test_meta.jsonl').keys()
audit = json.loads((DEST/'rerank-audit.json').read_bytes())
assert len(test)==284 and len(cases)==273 and not test & cases.keys()
assert cases.keys()==audit.keys()==index(DATA/'val_meta.jsonl').keys()
search = HybridIndex.load(DEST.parent/'kaggle-sbert/extracted/index')
safe = safe_pool(search, cases.keys() | test)
assert not safe & (cases.keys() | test)
print('eligible',len(safe),flush=True)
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
output = {}
vote = OutcomePredictor()
for year in sorted(set(cutoffs.values())):
    allowed = {k for k in safe if latest[k] < year}
    train = [search.judgments[k] for k in sorted(allowed) if search.judgments[k].outcome in LABELS]
    model = OutcomePredictor()
    counts = Counter(j.outcome for j in train)
    if len(counts)>1 and min(counts.values())>=2 and len(train)>=20:
        model.fit(train)
    keep = [i for i,c in enumerate(all_ids) if search.chunks[c].doc_id in allowed]
    search.store.ids = [all_ids[i] for i in keep]
    search.store.matrix = vectors[keep]
    search.bm25.ids = search.store.ids
    positions = {cid:i for i,cid in enumerate(chunk_ids)}
    search.bm25.weights = original_weights.tocsr()[[positions[c] for c in search.store.ids]].tocsc()
    for jid in cases:
        if cutoffs[jid]!=year:
            continue
        case = CaseInput.model_validate(cases[jid]['case'])
        cards = agent.run(case)
        assert {c.doc_id for c in cards} <= allowed
        output[jid] = dict(year=year, training=len(train), ids=[c.doc_id for c in cards],
            vote=vote.predict(case.facts,cards,case.legal_area).label.value,
            classifier=model.predict(case.facts,[],case.legal_area).label.value,
            combined=model.predict(case.facts,cards,case.legal_area).label.value)
    print(year,len(train),len(output),flush=True)
    (DEST/'cpu-predictor.json').write_text(json.dumps(output,indent=2))
