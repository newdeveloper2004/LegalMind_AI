"""Precedent Retrieval Agent (FE-3 / FR2.2-2.3): top-k precedent cards from the hybrid index."""
from __future__ import annotations

import re

from ..ingest import metadata as md
from ..retrieval.hybrid import DocHit, HybridIndex
from ..schemas import CaseInput, Precedent


def build_query(case: CaseInput) -> str:
    parts = [case.facts]
    if case.legal_area:
        parts.append(f"Legal area: {case.legal_area}.")
    return " ".join(parts)


def _query_terms(text: str) -> set[str]:
    from ..retrieval.bm25 import STOPWORDS

    return {t for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in STOPWORDS}


def hit_to_precedent(hit: DocHit, query_terms: set[str]) -> Precedent:
    j = hit.judgment
    # The key holding is drawn from the best-matching chunk first (most relevant to this case),
    # falling back to the whole judgment if that chunk has no holding-like sentence.
    holding_source = hit.best_chunk.text
    if j.court_analysis:
        holding_source = f"{j.court_analysis}\n{hit.best_chunk.text}"
    holding = md.extractive_holding(holding_source, query_terms)
    return Precedent(
        doc_id=j.doc_id,
        case_name=j.case_name or "(case name not stated in source)",
        year=j.year,
        court=j.court.value,
        citation=j.citation or "(unreported / citation not stated)",
        key_holding=holding,
        excerpt=hit.best_chunk.text[:1500],
        outcome=j.outcome,
        verdict_raw=j.verdict_raw,
        case_type=j.case_type,
        score=round(hit.score, 4),
        semantic_score=round(hit.semantic, 4),
        keyword_score=round(hit.keyword, 4),
        source_url=j.source_url,
    )


class PrecedentRetrievalAgent:
    def __init__(self, index: HybridIndex):
        self.index = index

    def run(self, case: CaseInput) -> list[Precedent]:
        query = build_query(case)
        hits = self.index.search(query, top_k=case.top_k, jurisdiction=case.jurisdiction,
                                 legal_area=case.legal_area)
        terms = _query_terms(query)
        return [hit_to_precedent(h, terms) for h in hits]
