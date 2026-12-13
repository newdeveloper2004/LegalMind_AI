"""Command line entry points.

    python -m judge_sim build-index   --judgments output/court_judgments/cleaned_judgments.jsonl.gz \
                                      --statutes output/statutes/all_statutes.csv
    python -m judge_sim train-predictor --judgments output/court_judgments/cleaned_judgments.jsonl.gz
    python -m judge_sim simulate --facts "..." --plaintiff "..." --respondent "..." --pdf ruling.pdf
    python -m judge_sim eval-retrieval
    python -m judge_sim serve
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from .config import settings


def cmd_build_index(a):
    from .ingest.loader import load_judgments
    from .retrieval.embedders import make_embedder
    from .retrieval.hybrid import HybridIndex
    from .retrieval.statutes import StatuteIndex, load_constitution, load_statutes

    t0 = time.time()
    judgments = load_judgments(*a.judgments)
    if a.limit:
        judgments = judgments[: a.limit]
    print(f"loaded {len(judgments)} judgments in {time.time() - t0:.1f}s")
    store = None
    if settings.vector_store == "pinecone":
        from .retrieval.vector_store import PineconeVectorStore

        store = PineconeVectorStore(settings.pinecone_index, settings.pinecone_namespace)
    index = HybridIndex.build(judgments, make_embedder(a.embedder or settings.embedder, settings.sbert_model), store,
                              settings.chunk_words, settings.chunk_overlap)
    index.save(a.out or settings.index_dir)
    print(f"indexed {len(index.chunks)} chunks in {time.time() - t0:.1f}s -> {a.out or settings.index_dir}")
    sections = load_statutes(a.statutes) if a.statutes else []
    constitution = a.constitution or settings.constitution_path
    if a.constitution or (a.statutes and constitution and Path(constitution).is_file()):
        sections.extend(load_constitution(constitution))
    if sections:
        st = StatuteIndex(sections)
        st.save(a.out or settings.index_dir)
        print(f"indexed {len(st.sections)} statute sections")


def cmd_train_predictor(a):
    from .ingest.loader import load_judgments
    from .prediction.outcome import OutcomePredictor

    js = load_judgments(*a.judgments)
    m = OutcomePredictor()
    metrics = m.fit(js)
    m.save(a.out or settings.predictor_path)
    print(metrics.pop("report"))
    print(json.dumps(metrics, indent=2))


def cmd_simulate(a):
    from .report.pdf import render_pdf
    from .schemas import CaseInput
    from .service import load_pipeline

    p = load_pipeline()
    case = CaseInput(facts=a.facts, legal_area=a.legal_area, jurisdiction=a.jurisdiction,
                     plaintiff=a.plaintiff, respondent=a.respondent)
    r = p.run(case)
    print(r.model_dump_json(indent=2, exclude={"precedents": {"__all__": {"excerpt"}}}))
    if a.pdf:
        Path(a.pdf).write_bytes(render_pdf(r))
        print(f"PDF written to {a.pdf}")


def cmd_eval_retrieval(a):
    """Self-retrieval check: use each sampled judgment's opening facts as the query; report hit@5 and latency."""
    import random
    import statistics

    from .prediction.outcome import facts_view
    from .service import load_pipeline

    p = load_pipeline()
    docs = list(p.index.judgments.values())
    random.Random(0).shuffle(docs)
    hits, lat = 0, []
    sample = docs[: a.n]
    for j in sample:
        q = " ".join(facts_view(j, 120).split()[2:])
        t0 = time.perf_counter()
        res = p.index.search(q, top_k=5)
        lat.append((time.perf_counter() - t0) * 1000)
        hits += any(h.judgment.doc_id == j.doc_id for h in res)
    print(json.dumps({"n": len(sample), "self_hit_at_5": round(hits / len(sample), 3),
                      "latency_ms_p50": round(statistics.median(lat), 1),
                      "latency_ms_p95": round(sorted(lat)[int(0.95 * len(lat)) - 1], 1)}, indent=2))


def cmd_serve(a):
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(), host=a.host, port=a.port)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="judge_sim")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-index")
    b.add_argument("--judgments", nargs="+", required=True)
    b.add_argument("--statutes")
    b.add_argument("--constitution", help="PakLex Constitution articles CSV to include in the statute index")
    b.add_argument("--embedder", choices=["sbert", "tfidf"])
    b.add_argument("--out")
    b.add_argument("--limit", type=int, default=0)
    b.set_defaults(fn=cmd_build_index)

    t = sub.add_parser("train-predictor")
    t.add_argument("--judgments", nargs="+", required=True)
    t.add_argument("--out")
    t.set_defaults(fn=cmd_train_predictor)

    s = sub.add_parser("simulate")
    s.add_argument("--facts", required=True)
    s.add_argument("--legal-area", default="")
    s.add_argument("--jurisdiction", default="")
    s.add_argument("--plaintiff", default="")
    s.add_argument("--respondent", default="")
    s.add_argument("--pdf")
    s.set_defaults(fn=cmd_simulate)

    e = sub.add_parser("eval-retrieval")
    e.add_argument("--n", type=int, default=200)
    e.set_defaults(fn=cmd_eval_retrieval)

    v = sub.add_parser("serve")
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(fn=cmd_serve)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
