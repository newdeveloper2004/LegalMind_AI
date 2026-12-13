"""Precedent Retrieval Agent (FE-3 / FR2.2-2.3): top-k precedent cards from the hybrid index."""
from __future__ import annotations

import re

from .precedent_rank import rerank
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


_SALE_PRICE = re.compile(r"\b(?:sale price|purchase price|price of (?:the )?goods|sale consideration|price payable)\b", re.I)
_UNPAID = re.compile(r"\b(?:unpaid|non[- ]payment|outstanding|arrears|(?:failed|refus\w+|neglect\w+)\s+to\s+pay|stop(?:ped|ping)?\s+paying|suspension of installment payment)\b", re.I)
_OTHER_SALE_ISSUES = re.compile(r"\b(?:eminent domain|compulsory acquisition|land acquisition|public procurement|conveyance deed|documentary credit|letter of credit|defective products?)\b", re.I)
_SALE_OF_GOODS = re.compile(r"\b(?:sale of goods|(?:price|delivery|ownership|property) (?:of|in) (?:the )?goods|goods (?:were |was )?(?:sold|delivered|supplied))\b", re.I)
_FEDERAL_CIVIL_SERVICE = re.compile(r"\bCivil Servants Act\s*,?\s*1973\b", re.I)
_OTHER_EMPLOYMENT_HOLDING = re.compile(r"\b(?:ad[- ]hoc|sub[- ]section\s*\(3\)|workman|standing orders|deputation)\b", re.I)


def _matches_issue(case: CaseInput, holding: str, excerpt: str, query_terms: set[str]) -> bool:
    area = case.legal_area.lower()
    facts = case.facts.lower()
    evidence = f"{holding}\n{excerpt}"
    if "contract" in area and re.search(r"\b(?:goods|materials|merchandise)\b", facts) and _UNPAID.search(facts):
        return bool(_SALE_OF_GOODS.search(evidence) and _SALE_PRICE.search(evidence)
                    and _UNPAID.search(evidence) and not _OTHER_SALE_ISSUES.search(evidence))
    if "employment" in area and "probation" in facts and "notice" in facts and "terminat" in facts:
        if case.jurisdiction.lower() == "federal" and "civil servant" in facts:
            if not _FEDERAL_CIVIL_SERVICE.search(evidence) or _OTHER_EMPLOYMENT_HOLDING.search(holding):
                return False
        return all(re.search(pattern, evidence, re.I) for pattern in (
            r"\bprobation\w*\b", r"\b(?:terminat\w*|dismiss\w*|discharg\w*)\b", r"\bnotice\b",
        ))
    return len(query_terms & _query_terms(evidence)) >= min(2, len(query_terms)) if query_terms else False


def _passage_signature(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return set(zip(words, words[1:], words[2:], words[3:])) if len(words) >= 16 else set()


def _near_duplicate(signature: set[tuple[str, ...]], seen: list[set[tuple[str, ...]]]) -> bool:
    return bool(signature) and any(len(signature & other) / len(signature | other) >= 0.85 for other in seen)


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
        remedy_granted=j.remedy_granted,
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
        hits = self.index.search(query, top_k=max(case.top_k, 20), jurisdiction=case.jurisdiction,
                                 legal_area=case.legal_area)
        terms = _query_terms(case.facts)
        citations: set[str] = set()
        signatures: list[set[tuple[str, ...]]] = []
        precedents: list[Precedent] = []
        for hit, fields in rerank(case, hits):
            card = hit_to_precedent(hit, terms).model_copy(update=fields)
            if not _matches_issue(case, card.key_holding, card.excerpt, terms):
                continue
            citation = md.normalise_citation(hit.judgment.citation)
            passages = [_passage_signature(card.key_holding), _passage_signature(card.excerpt)]
            if (citation and citation in citations) or any(_near_duplicate(passage, signatures) for passage in passages):
                continue
            if citation:
                citations.add(citation)
            signatures.extend(passage for passage in passages if passage)
            precedents.append(card)
            if len(precedents) == case.top_k:
                break
        return precedents
