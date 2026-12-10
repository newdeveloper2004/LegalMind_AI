"""PakLex RAG chunks -> search indexes for LegalMind retrieval.

Input : output/rag/chunks.jsonl       (scripts/14_chunk_corpus.py)
        output/rag/embeddings.npy     (notebooks/legalmind_embed_kaggle.ipynb; float16, row i = chunk_ids[i])
        output/rag/chunk_ids.json
Output: output/rag/chunks.sqlite      chunk store: row number -> chunk_id, header, text, metadata (JSON)
        output/rag/bm25/              BM25 keyword index (bm25s), rows in the same order
        output/logs/index_report.txt

The dense index is not written to disk: legalmind_rag/retriever.py loads embeddings.npy into a FAISS
IndexFlatIP (exact cosine search) at start-up, which takes about a second.
"""

import json
import os
import re
import sqlite3
import sys
import time

import bm25s
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG = os.path.join(ROOT, "application", "output", "rag")
sys.path.insert(0, os.path.join(ROOT, "application"))
from legalmind_rag.text import bm25_tokens  # noqa: E402  (same tokenizer at index and query time)


def main():
    t0 = time.time()
    ids = json.load(open(os.path.join(RAG, "chunk_ids.json"), encoding="utf-8"))
    emb = np.load(os.path.join(RAG, "embeddings.npy"), mmap_mode="r")
    assert emb.shape == (len(ids), 1024), emb.shape

    db_path = os.path.join(RAG, "chunks.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE chunks (row INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, doc_id TEXT, doc_type TEXT, "
               "header TEXT, title TEXT, text TEXT, meta TEXT)")
    corpus_tokens, n = [], 0
    core = {"chunk_id", "doc_id", "doc_type", "header", "title", "text"}
    with open(os.path.join(RAG, "chunks.jsonl"), encoding="utf-8") as f:
        batch = []
        for row, line in enumerate(f):
            r = json.loads(line)
            assert r["chunk_id"] == ids[row], f"order mismatch at row {row}"
            meta = {k: v for k, v in r.items() if k not in core}
            batch.append((row, r["chunk_id"], r["doc_id"], r["doc_type"], r["header"], r.get("title", ""),
                          r["text"], json.dumps(meta, ensure_ascii=False)))
            corpus_tokens.append(bm25_tokens(f"{r['header']} {r.get('title', '')} {r['text']}"))
            n += 1
            if len(batch) == 5000:
                db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", batch)
                batch = []
        db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", batch)
    db.execute("CREATE INDEX idx_doc ON chunks(doc_id)")
    db.commit()
    db.close()
    assert n == len(ids)
    t1 = time.time()

    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(corpus_tokens, show_progress=False)
    retriever.save(os.path.join(RAG, "bm25"))
    t2 = time.time()

    lines = ["RAG indexes (scripts/15_build_indexes.py)", "=" * 40,
             f"chunks: {n}  embeddings: {emb.shape} {emb.dtype}",
             f"chunks.sqlite: {os.path.getsize(db_path) / 1e6:.0f} MB ({t1 - t0:.0f} s)",
             f"bm25 index: {sum(os.path.getsize(os.path.join(RAG, 'bm25', x)) for x in os.listdir(os.path.join(RAG, 'bm25'))) / 1e6:.0f} MB, "
             f"vocabulary {len(retriever.vocab_dict)} ({t2 - t1:.0f} s)"]
    txt = "\n".join(lines)
    os.makedirs(os.path.join(ROOT, "output", "logs"), exist_ok=True)
    open(os.path.join(ROOT, "output", "logs", "index_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
