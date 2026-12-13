"""Statute retrieval for the "applicable law" part of the ruling (FR2.4, BR-5).

PakLex statutes and Constitution articles share the same lookup. Explicit citations and
issue-specific provisions take priority over BM25 title and text matches.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..schemas import CaseInput, Precedent, StatuteRef, StatuteSection
from .bm25 import BM25Index
from .legal_references import CONSTITUTION, LegalReferenceLookup
from .statute_excerpts import subsection_excerpt

_BAIL = re.compile(
    r"\b(?:(?:pre[- ]arrest|post[- ]arrest|anticipatory) bail|"
    r"(?:seeks?|sought|seeking|requested|applied for|cancellation of|application for) bail)\b",
    re.I,
)
_PRE_ARREST = re.compile(r"\b(?:pre[- ]arrest|anticipatory) bail\b", re.I)
_BAIL_CANCELLATION = re.compile(r"\b(?:cancel(?:lation of)?|revocation of) (?:pre[- ]arrest |post[- ]arrest )?bail\b", re.I)
_CRPC = "Code of Criminal Procedure 1898"
_CRPC_BAIL = "CodeofCriminalProcedure1898-s497"
_CIVIL_SERVICE_TERMINATION = "CivilServantsAct1973-s11"
_EVIDENCE_WORDS = 900
_GENERAL_EXCERPT_WORDS = 240
_ISSUE_PROVISIONS = (
    (r"\b(?:arbitral award|arbitration award|objections? to (?:the |an )?award)\b|"
     r"\barbitration\b.{0,140}\baward\b",
     (("ArbitrationAct1940-s30", ()), ("ArbitrationAct1940-s16", ()),
      ("ArbitrationAct1940-s15", ()), ("ArbitrationAct1940-s17", ()))),
    (r"\b(?:special court|scheduled offen[cs]e)\b.{0,210}\b(?:anti[- ]rape|frame[ds]? charges?)\b|"
     r"\banti[- ]rape\b.{0,260}\b(?:special court|scheduled offen[cs]e|framing .*?charges?)\b",
     (("AntiRapeInvestigationandTrialAct2021-s16", ("3",)),)),
    (r"\b(?:fir|first information report)\b.{0,200}\b(?:cancell?ation|cancell?ed|cancell?ing)\b|"
     r"\b(?:cancell?ation|cancell?ed|cancell?ing)\b.{0,200}\b(?:fir|police report)\b",
     (("CodeofCriminalProcedure1898-s173", ("1",)),)),
    (r"\b(?:consumer (?:court|protection)|islamabad consumer)\b",
     (("IslamabadConsumersProtectionAct1995-s6", ("2",)), ("IslamabadConsumersProtectionAct1995-s8", ()))),
    (r"\b(?:cross[- ]examin\w*)\b.{0,130}\b(?:examination[- ]in[- ]chief|recall|witness|medical officer)\b|"
     r"\b(?:witness|medical officer|recall)\b.{0,160}\bcross[- ]examin",
     (("QanuneShahadatOrder1984-s133", ()), ("QanuneShahadatOrder1984-s150", ()))),
    (r"\b(?:NADRA|CNIC)\b.{0,170}\b(?:citizenship|citizens?|aliens?)\b",
     (("PakistanCitizenshipAct1951-s4", ()), ("PakistanCitizenshipAct1951-s19", ()),
      ("NationalDatabaseandRegistrationAuthorityOrdinance2000-s9", ()),
      ("CodeofCivilProcedure1908-s9", ()))),
    (r"\b(?:PEMRA|cable tv)\b.{0,200}\b(?:licen[cs]es?|freedom|constitutional)\b",
     (("PakistanElectronicMediaRegulatoryAuthorityOrdinance2002-s19", ()),
      ("ConstitutionPakistan1973-art18", ()), ("ConstitutionPakistan1973-art19", ()),
      ("ConstitutionPakistan1973-art25", ()))),
    (r"\b(?:land acquisition|acquisition of (?:the |their )?lands?|land (?:was |is )?acquired|without proper acquisition)\b",
     (("LandAcquisitionAct1894-s4", ()), ("LandAcquisitionAct1894-s23", ()),
      ("ConstitutionPakistan1973-art24", ()))),
    (r"\b(?:guardianship|custody|visitation)\b.{0,100}\b(?:minors?|child|children)\b",
     (("GuardiansandWardsAct1890-s17", ()), ("GuardiansandWardsAct1890-s25", ()))),
    (r"\b(?:murder|homicide)\b.{0,160}\b(?:death sentence|sentenced|convict\w*|acquit\w*|appeal)\b|"
     r"\b(?:sentenced|convict\w*|acquit\w*|appeal)\b.{0,110}\b(?:murder|homicide)\b",
     (("PakistanPenalCode1860-s302", ()),)),
    (r"\b(?:suit|decree)\b.{0,210}\b(?:specific performance|power of attorney)\b|"
     r"\b(?:specific performance|power of attorney)\b.{0,160}\b(?:appeal|decree)\b",
     (("SpecificReliefAct1877-s12", ()), ("CodeofCivilProcedure1908-s100", ()))),
    (r"\b(?:fgei|f\.g\.e\.i\.|federal government educational institutions)\b.{0,190}\b(?:appointment|recruitment|deputation)\w*",
     (("CivilServantsAct1973-s5", ()),)),
    (r"\b(?:revision|second appeal)\b.{0,160}\b(?:decree|civil court)\b",
     (("CodeofCivilProcedure1908-s115", ()),)),
)
_ACT_YEAR = re.compile(r"(?:,?\s+)((?:18|19|20)\d{2})\s*$")
_REGIONAL_ACT = {
    "islamabad": {"islamabad capital territory", "islamabad"},
    "punjab": {"punjab"},
    "sindh": {"sindh"},
    "balochistan": {"balochistan"},
    "khyber pakhtunkhwa": {"khyber pakhtunkhwa"},
}


def _available(section: StatuteSection, jurisdiction: str, as_of_year: int | None) -> bool:
    act = section.act_name.casefold()
    year = _ACT_YEAR.search(act)
    if as_of_year is not None and year and int(year[1]) > as_of_year:
        return False
    province = jurisdiction.strip().casefold()
    if province in _REGIONAL_ACT:
        for region, names in _REGIONAL_ACT.items():
            if region != province and any(re.search(r"\b" + name + r"\b", act) for name in names):
                return False
    return True


def _norm_act(name: str) -> str:
    name = re.sub(r"\b(?:the|of|and)\b", " ", name.lower())
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def load_statutes(path: str | Path) -> list[StatuteSection]:
    path = Path(path)
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[StatuteSection] = []
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("is_active", "True")).lower() == "false":
                continue
            text = (r.get("section_text") or "").strip()
            if len(text.split()) < 8:
                continue
            out.append(StatuteSection(
                section_id=r.get("section_id") or f"{r.get('act_name')}-{r.get('section_number')}",
                act_name=(r.get("act_name") or "").strip(),
                section_number=(r.get("section_number") or "").strip(),
                section_title=(r.get("section_title") or "").strip(),
                text=text,
                legal_area=(r.get("legal_area") or "").strip(),
                source_url=(r.get("source_url") or "").strip(),
            ))
    return out


def load_constitution(path: str | Path) -> list[StatuteSection]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return [
            StatuteSection(
                section_id=f"ConstitutionPakistan1973-art{row['article_number'].strip().upper()}",
                act_name=CONSTITUTION,
                section_number=f"Article {row['article_number'].strip().upper()}",
                section_title=row["article_title"].strip(),
                text=row["article_text"].strip(),
                legal_area="Constitutional Law",
                source_url=row.get("source_url", ""),
            )
            for row in csv.DictReader(fh)
            if row["article_text"].strip() and row["article_title"].strip().casefold() not in {"omitted", "repealed"}
        ]


class StatuteIndex:
    def __init__(self, sections: list[StatuteSection]):
        self.sections = {s.section_id: s for s in sections}
        self.sections_by_act = {(s.act_name, s.section_number): s for s in self.sections.values()}
        unique_sections = list(self.sections.values())
        self.citations = LegalReferenceLookup(unique_sections)
        self.bm25 = BM25Index().fit(
            [s.section_id for s in unique_sections],
            [f"{s.act_name} {s.section_title} {s.section_title} {s.text}" for s in unique_sections],
        )

    def search(self, query: str, precedents: list[Precedent] | None = None, cited_acts: list[str] | None = None,
               legal_area: str = "", top_k: int = 4, *, preferred: tuple[tuple[str, str], ...] = (),
               issue_provisions: tuple[tuple[str, tuple[str, ...]], ...] = (), jurisdiction: str = "",
               as_of_year: int | None = None, grounded: bool = False) -> list[StatuteRef]:
        exact = [ref for ref in self.citations.find(query, legal_area)
                 if _available(ref.section, "", as_of_year)]
        exact_sections = {ref.section.section_id: ref.section for ref in exact}
        subsections: dict[str, set[str]] = {}
        for ref in exact:
            subsections.setdefault(ref.section.section_id, set()).update(ref.subsections)

        if _BAIL.search(query) and (not legal_area or "criminal" in legal_area.casefold()):
            bail = ((_CRPC, "498"), (_CRPC, "497")) if _PRE_ARREST.search(query) else ((_CRPC, "497"),)
            # The legal test for granting or cancelling bail must stay visible even
            # when the facts list many Penal Code charges before the request.
            selected = {
                section.section_id: section for key in bail if (section := self.sections_by_act.get(key)) is not None
            }
            # The ordinary bail test and further-inquiry provision qualify one another.
            if not subsections.get(_CRPC_BAIL):
                subsections[_CRPC_BAIL] = {"1", "2", "5"} if _BAIL_CANCELLATION.search(query) else {"1", "2"}
        else:
            selected = {}
        if not grounded:
            selected.update(exact_sections)
        for key in preferred:
            if section := self.sections_by_act.get(key):
                selected.setdefault(section.section_id, section)
                if section.section_id == _CIVIL_SERVICE_TERMINATION and not subsections.get(section.section_id):
                    subsections[section.section_id] = {"1"}

        for sid, focus in issue_provisions:
            if (section := self.sections.get(sid)) and _available(section, jurisdiction, as_of_year):
                selected.setdefault(sid, section)
                if focus and sid not in subsections:
                    subsections[sid] = set(focus)
        selected.update(exact_sections)
        hits = self.bm25.query(query, 300)
        top = (hits[0][1] or 1.0) if hits else 1.0
        acts = {_norm_act(a) for a in (cited_acts or []) if a}
        named_acts = self.citations.mentioned_acts(query)
        # When the facts explicitly cite an Act or identify a supported procedural issue,
        # avoid filling spare slots with unrelated statutes.
        focus_acts = {section.act_name for section in selected.values()} | named_acts if selected else set()
        scored = []
        for sid, score in hits:
            s = self.sections[sid]
            if not _available(s, jurisdiction, as_of_year):
                continue
            if grounded and focus_acts and s.act_name not in focus_acts:
                continue
            val = score / top
            if s.act_name in named_acts:
                val += 0.65
            if acts and _norm_act(s.act_name) in acts:
                val += 0.5
            if legal_area and s.legal_area and legal_area.lower() in s.legal_area.lower():
                val += 0.1
            scored.append((val, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        candidates = list(selected.values()) + [s for _, s in scored if s.section_id not in selected]
        remaining = _EVIDENCE_WORDS
        per_act: Counter[str] = Counter()
        refs = []
        for section in candidates:
            if len(refs) >= top_k or remaining <= 0:
                break
            if section.section_id not in selected and per_act[section.act_name] >= 2:
                continue
            focus = tuple(subsections.get(section.section_id, ()))
            limit = remaining if focus else min(
                remaining, 430 if section.section_id in selected else _GENERAL_EXCERPT_WORDS,
            )
            excerpt = subsection_excerpt(section.text, query, focus, limit)
            if not excerpt:
                continue
            refs.append(StatuteRef(section_id=section.section_id, label=section.label, text=section.text,
                                   source_url=section.source_url, excerpt=excerpt))
            per_act[section.act_name] += 1
            remaining -= len(excerpt.split())
        return refs

    def search_grounded(self, case: CaseInput, query: str, cited_acts: list[str], top_k: int) -> list[StatuteRef]:
        area = case.legal_area.casefold()
        facts = case.facts.casefold()
        preferred: tuple[tuple[str, str], ...] = ()
        if "contract" in area and re.search(r"\b(?:agreement|contract)\b", facts) and re.search(
            r"\b(?:unpaid|payment|pay|breach|perform\w*)\b", facts,
        ):
            preferred = (("Contract Act 1872", "37"), ("Contract Act 1872", "73"))
            if re.search(r"\b(?:goods|materials|merchandise)\b", facts):
                preferred = (("Sale of Goods Act 1930", "55"),) + preferred
        elif ("employment" in area and re.search(r"\b(?:dismiss\w*|terminat\w*|reinstat\w*)\b", facts)
              and re.search(r"\bfederal civil servant\b", facts)):
            preferred = (("Civil Servants Act 1973", "11"),)
        issue = tuple(provision for pattern, provisions in _ISSUE_PROVISIONS
                      if re.search(pattern, facts, re.S) for provision in provisions)
        # Ground the ruling in user facts. A retrieved judgment may discuss a different
        # statute, jurisdiction or version even when its subject matter is similar.
        return self.search(query, legal_area=case.legal_area, top_k=top_k, preferred=preferred,
                           issue_provisions=issue, jurisdiction=case.jurisdiction, as_of_year=case.as_of_year,
                           grounded=True)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with gzip.open(path / "statutes.jsonl.gz", "wt", encoding="utf-8") as fh:
            for s in self.sections.values():
                fh.write(s.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: str | Path, extra: list[StatuteSection] | None = None) -> "StatuteIndex":
        sections = []
        stored_path = Path(path) / "statutes.jsonl.gz"
        if stored_path.is_file():
            with gzip.open(stored_path, "rt", encoding="utf-8") as fh:
                sections = [StatuteSection.model_validate_json(line) for line in fh]
        return cls(sections + (extra or []))
