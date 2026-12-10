"""Hybrid retrieval (FE-2 / FR2.2): Sentence-BERT semantic search fused with BM25 keyword ranking.

Scores from each retriever are min-max normalised over the candidate pool, fused as
    score = w * semantic + (1 - w) * keyword
at chunk level, then aggregated to judgment level (best chunk + a small bonus for
additional matching chunks). A light court-hierarchy prior favours the Supreme Court
(binding on all courts under Article 189) and the High Court of the selected province.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ingest.chunker import chunk_judgment
from ..schemas import Chunk, Court, Judgment
from .bm25 import BM25Index
from .embedders import Embedder, load_embedder
from .vector_store import InMemoryVectorStore, VectorStore

log = logging.getLogger(__name__)

_JURISDICTION_COURT = {
    "punjab": Court.LHC, "lahore": Court.LHC,
    "sindh": Court.SHC, "karachi": Court.SHC,
    "federal": Court.SCP, "islamabad": Court.SCP,
}


@dataclass
class DocHit:
    judgment: Judgment
    score: float
    semantic: float
    keyword: float
    best_chunk: Chunk
    matched_chunks: int = 1


@dataclass
class HybridIndex:
    embedder: Embedder
    store: VectorStore
    bm25: BM25Index
    judgments: dict[str, Judgment] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    semantic_weight: float = 0.6
    candidate_pool: int = 50

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, judgments: list[Judgment], embedder: Embedder, store: VectorStore | None = None,
              chunk_words: int = 220, chunk_overlap: int = 40, batch_size: int = 64, **kw) -> "HybridIndex":
        store = store or InMemoryVectorStore()
        chunks: list[Chunk] = []
        for j in judgments:
            chunks.extend(chunk_judgment(j, chunk_words, chunk_overlap))
        texts = [c.text for c in chunks]
        log.info("indexing %d judgments as %d chunks", len(judgments), len(chunks))
        embedder.fit(texts)
        for i in range(0, len(chunks), 2048):
            part = chunks[i:i + 2048]
            vecs = embedder.encode([c.text for c in part], batch_size=batch_size)
            store.upsert([c.chunk_id for c in part], vecs, [{"doc_id": c.doc_id, "ordinal": c.ordinal} for c in part])
        bm25 = BM25Index().fit([c.chunk_id for c in chunks], texts)
        return cls(embedder=embedder, store=store, bm25=bm25,
                   judgments={j.doc_id: j for j in judgments},
                   chunks={c.chunk_id: c for c in chunks}, **kw)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.embedder.save(path)
        self.store.save(path)
        self.bm25.save(path)
        with (path / "judgments.jsonl").open("w", encoding="utf-8") as fh:
            for j in self.judgments.values():
                fh.write(j.model_dump_json() + "\n")
        with (path / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks.values():
                fh.write(c.model_dump_json() + "\n")
        (path / "index_meta.json").write_text(json.dumps({
            "n_judgments": len(self.judgments), "n_chunks": len(self.chunks),
            "embedder": self.embedder.name, "dim": self.embedder.dim,
            "store": type(self.store).__name__,
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path, store: VectorStore | None = None, **kw) -> "HybridIndex":
        path = Path(path)
        embedder = load_embedder(path)
        store = store or InMemoryVectorStore.load(path)
        bm25 = BM25Index.load(path)
        judgments = {}
        with (path / "judgments.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                j = Judgment.model_validate_json(line)
                judgments[j.doc_id] = j
        chunks = {}
        with (path / "chunks.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                c = Chunk.model_validate_json(line)
                chunks[c.chunk_id] = c
        return cls(embedder=embedder, store=store, bm25=bm25, judgments=judgments, chunks=chunks, **kw)

    # ------------------------------------------------------------------ search
    @staticmethod
    def _minmax(hits: list[tuple[str, float]]) -> dict[str, float]:
        if not hits:
            return {}
        vals = np.array([s for _, s in hits], dtype=np.float32)
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-9:
            return {cid: 1.0 for cid, _ in hits}
        return {cid: (s - lo) / (hi - lo) for cid, s in hits}

    def _court_prior(self, j: Judgment, jurisdiction: str) -> float:
        prior = 0.05 if j.court == Court.SCP else 0.0
        target = _JURISDICTION_COURT.get(jurisdiction.lower().strip()) if jurisdiction else None
        if target and target != Court.SCP and j.court == target:
            prior += 0.03
        return prior

    def search(self, query: str, top_k: int = 5, jurisdiction: str = "", legal_area: str = "",
               courts: set[Court] | None = None) -> list[DocHit]:
        t0 = time.perf_counter()
        pool = max(self.candidate_pool, top_k * 10)
        qvec = self.embedder.encode([query])[0]
        sem = self._minmax(self.store.query(qvec, pool))
        kw_query = f"{query} {legal_area}".strip()
        kw = self._minmax(self.bm25.query(kw_query, pool))

        w = self.semantic_weight
        per_doc: dict[str, DocHit] = {}
        for cid in set(sem) | set(kw):
            chunk = self.chunks.get(cid)
            if chunk is None:
                continue
            j = self.judgments.get(chunk.doc_id)
            if j is None or (courts and j.court not in courts):
                continue
            s, k = sem.get(cid, 0.0), kw.get(cid, 0.0)
            fused = w * s + (1 - w) * k
            hit = per_doc.get(j.doc_id)
            if hit is None:
                per_doc[j.doc_id] = DocHit(j, fused, s, k, chunk)
            else:
                hit.matched_chunks += 1
                if fused > hit.score:
                    hit.score, hit.semantic, hit.keyword, hit.best_chunk = fused, s, k, chunk

        for hit in per_doc.values():
            hit.score += 0.02 * min(hit.matched_chunks - 1, 5) + self._court_prior(hit.judgment, jurisdiction)
            if legal_area and hit.judgment.legal_area and legal_area.lower() in hit.judgment.legal_area.lower():
                hit.score += 0.03

        ranked = sorted(per_doc.values(), key=lambda h: h.score, reverse=True)[:top_k]
        log.debug("hybrid search %.1f ms", (time.perf_counter() - t0) * 1000)
        return ranked
