"""Citation integrity (FE-6 / BR-5): only cite what was retrieved.

The judge agent sees numbered SOURCES ([1]..[k] precedents, then statutes) and is told to cite
by number, the same format the LLaMA 3 model is fine-tuned on. The guard then checks:
  * every [n] marker points at a real source,
  * every law-report citation (e.g. "PLD 2010 SC 475", "2015 SCMR 1234") belongs to a retrieved precedent,
  * every "A v. B" case name belongs to a retrieved precedent (the user's own parties are ignored),
  * every Act / Ordinance / Code named appears somewhere in the sources or the user's facts.
Violations trigger regeneration (handled by the graph); after the last attempt they are stripped.
Valid markers are finally rendered as "Case Name (Citation)" / "Section X, Act".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..ingest import metadata as md
from ..schemas import CitationAudit, Precedent, Ruling, StatuteRef

MARKER_RE = re.compile(r"\[(\d{1,2})\]")
CASE_REF_RE = re.compile(
    r"\b((?:M/s\.?\s+)?[A-Z][\w.&'()-]*(?:\s+(?:[A-Z][\w.&'()-]*|and|of|&)){0,6})\s+(?:v\.|vs\.?|versus)\s+"
    r"((?:M/s\.?\s+)?[A-Z][\w.&'()-]*(?:\s+(?:[A-Z][\w.&'()-]*|and|of|&)){0,6})"
)
ACT_RE = re.compile(
    r"\b((?:[A-Z][\w'()-]*\s+){1,7}?(?:Act|Ordinance|Code|Order|Rules|Regulations))(?:,?\s*(?:of\s+)?((?:18|19|20)\d{2}))?"
)
_GENERIC_ACT = {"the act", "this act", "said act", "the code", "this order", "the order", "the ordinance",
                "the rules", "said ordinance", "impugned order", "the said order", "final order"}

RULING_FIELDS = ("findings_of_fact", "applicable_law", "legal_reasoning", "verdict", "remedy")
REMOVED = "[reference removed: not in retrieved sources]"
_DISPOSITION_FIELDS = ("scope", "current_request", "remedy", "remand_to", "deadline")
_CHANGE_FIELDS = ("order", "change", "preserved")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@dataclass
class Sources:
    precedents: list[Precedent]
    statutes: list[StatuteRef]
    facts: str = ""
    parties: tuple[str, str] = ("", "")

    @property
    def n(self) -> int:
        return len(self.precedents) + len(self.statutes)

    def item(self, i: int):
        """1-based marker -> precedent or statute"""
        if 1 <= i <= len(self.precedents):
            return self.precedents[i - 1]
        j = i - len(self.precedents)
        if 1 <= j <= len(self.statutes):
            return self.statutes[j - 1]
        return None

    def corpus_text(self) -> str:
        parts = [self.facts]
        parts += [f"{p.case_name} {p.key_holding} {p.excerpt}" for p in self.precedents]
        parts += [f"{s.label} {s.text}" for s in self.statutes]
        return _norm(" ".join(parts))


def find_violations(ruling: Ruling, src: Sources) -> tuple[list[str], list[str]]:
    allowed_cites = {md.normalise_citation(p.citation) for p in src.precedents if p.citation}
    allowed_names = [_norm(p.case_name) for p in src.precedents if p.case_name]
    party_names = [_norm(p) for p in src.parties if p]
    corpus = src.corpus_text()
    found, bad = [], []

    texts = [getattr(ruling, field) for field in RULING_FIELDS]
    for decision in ruling.dispositions:
        texts.extend(getattr(decision, field) for field in _DISPOSITION_FIELDS)
        texts.extend(decision.conditions)
        for change in decision.order_changes:
            texts.extend(getattr(change, field) for field in _CHANGE_FIELDS)
    for text in texts:
        for m in MARKER_RE.finditer(text):
            found.append(m.group(0))
            if src.item(int(m.group(1))) is None:
                bad.append(m.group(0))
        for c in md.find_citations(text):
            found.append(c)
            if c not in allowed_cites:
                bad.append(c)
        for m in CASE_REF_RE.finditer(text):
            ref = m.group(0)
            sides = [_norm(g) for g in m.groups()]
            if party_names and all(any(pn and (pn in s or s in pn) for pn in party_names) for s in sides):
                continue  # the user's own case
            found.append(ref)
            n = _norm(ref)
            if not any(n and (n in a or a in n) for a in allowed_names):
                bad.append(ref)
        for m in ACT_RE.finditer(text):
            name = m.group(1).strip()
            if name.lower() in _GENERIC_ACT or len(name.split()) < 2:
                continue
            found.append(m.group(0))
            if _norm(name) not in corpus:
                bad.append(m.group(0))
    return list(dict.fromkeys(found)), list(dict.fromkeys(bad))


def strip_violations(ruling: Ruling, violations: list[str]) -> Ruling:
    data = ruling.model_dump()
    def clean(text):
        for v in sorted(violations, key=len, reverse=True):
            text = text.replace(v, REMOVED)
        return text

    for field in RULING_FIELDS:
        data[field] = clean(data[field])
    for decision in data["dispositions"]:
        for field in _DISPOSITION_FIELDS:
            decision[field] = clean(decision[field])
        decision["conditions"] = list(map(clean, decision["conditions"]))
        for change in decision["order_changes"]:
            for field in _CHANGE_FIELDS:
                change[field] = clean(change[field])
    return Ruling(**data)


def render_markers(ruling: Ruling, src: Sources) -> Ruling:
    data = ruling.model_dump()
    used_p, used_s = [], []

    def sub(m: re.Match) -> str:
        it = src.item(int(m.group(1)))
        if isinstance(it, Precedent):
            used_p.append(it.doc_id)
            return f"{it.case_name} ({it.citation})"
        if isinstance(it, StatuteRef):
            used_s.append(it.section_id)
            return it.label
        return m.group(0)

    for field in RULING_FIELDS:
        data[field] = MARKER_RE.sub(sub, data[field])
    for decision in data["dispositions"]:
        for field in _DISPOSITION_FIELDS:
            decision[field] = MARKER_RE.sub(sub, decision[field])
        decision["conditions"] = [MARKER_RE.sub(sub, item) for item in decision["conditions"]]
        for change in decision["order_changes"]:
            for field in _CHANGE_FIELDS:
                change[field] = MARKER_RE.sub(sub, change[field])
    data["cited_precedents"] = list(dict.fromkeys(used_p))
    data["cited_statutes"] = list(dict.fromkeys(used_s))
    return Ruling(**data)


def audit(ruling: Ruling, src: Sources, regenerations: int = 0, removed: list[str] | None = None) -> CitationAudit:
    found, bad = find_violations(ruling, src)
    allowed = [f"[{i + 1}] {p.case_name} ({p.citation})" for i, p in enumerate(src.precedents)]
    allowed += [f"[{len(src.precedents) + i + 1}] {s.label}" for i, s in enumerate(src.statutes)]
    return CitationAudit(passed=not bad, allowed_citations=allowed, found_citations=found,
                         removed_citations=removed or [], regenerations=regenerations)
