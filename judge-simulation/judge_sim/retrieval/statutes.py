"""Statute retrieval for the "applicable law" part of the ruling (FR2.4, BR-5).

Sections come from the PakLex statutes sub-dataset (output/statutes/all_statutes.csv).
Ranking: BM25 over section title + text, boosted for Acts that the retrieved precedents
themselves cite (`statutes_cited`), which keeps the law grounded in how courts decided
similar cases.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from pathlib import Path

from ..schemas import CaseInput, Precedent, StatuteRef, StatuteSection
from .bm25 import BM25Index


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


class StatuteIndex:
    def __init__(self, sections: list[StatuteSection]):
        self.sections = {s.section_id: s for s in sections}
        self.sections_by_act = {(s.act_name, s.section_number): s for s in self.sections.values()}
        self.bm25 = BM25Index().fit(
            [s.section_id for s in sections],
            [f"{s.act_name} {s.section_title} {s.section_title} {s.text}" for s in sections],
        )

    def search(self, query: str, precedents: list[Precedent] | None = None, cited_acts: list[str] | None = None,
               legal_area: str = "", top_k: int = 4) -> list[StatuteRef]:
        hits = self.bm25.query(query, 300)
        if not hits:
            return []
        top = hits[0][1] or 1.0
        acts = {_norm_act(a) for a in (cited_acts or []) if a}
        scored = []
        for sid, score in hits:
            s = self.sections[sid]
            val = score / top
            if acts and _norm_act(s.act_name) in acts:
                val += 0.5
            if legal_area and s.legal_area and legal_area.lower() in s.legal_area.lower():
                val += 0.1
            scored.append((val, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        out, per_act = [], {}
        for _, s in scored:
            if per_act.get(s.act_name, 0) >= 2:  # diversity: at most two sections per Act
                continue
            per_act[s.act_name] = per_act.get(s.act_name, 0) + 1
            out.append(StatuteRef(section_id=s.section_id, label=s.label, text=s.text[:1500], source_url=s.source_url))
            if len(out) >= top_k:
                break
        return out

    def search_grounded(self, case: CaseInput, query: str, cited_acts: list[str], top_k: int) -> list[StatuteRef]:
        area = case.legal_area.casefold()
        facts = case.facts.casefold()
        if "contract" in area and re.search(r"\b(?:agreement|contract)\b", facts) and re.search(
            r"\b(?:unpaid|payment|pay|breach|perform\w*)\b", facts,
        ):
            sections = [("Contract Act 1872", "37"), ("Contract Act 1872", "73")]
            if re.search(r"\b(?:goods|materials|merchandise)\b", facts):
                sections.insert(0, ("Sale of Goods Act 1930", "55"))
        elif "employment" in area and re.search(r"\b(?:dismiss\w*|terminat\w*|reinstat\w*)\b", facts):
            # A federal jurisdiction field alone does not establish civil-service status.
            sections = [("Civil Servants Act 1973", "11")] if re.search(
                r"\bfederal civil servant\b", facts,
            ) else []
        else:
            return self.search(query, cited_acts=cited_acts, legal_area=case.legal_area, top_k=top_k)
        return [
            StatuteRef(section_id=s.section_id, label=s.label, text=s.text[:1500], source_url=s.source_url)
            for key in sections[:top_k] if (s := self.sections_by_act.get(key)) is not None
        ]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with gzip.open(path / "statutes.jsonl.gz", "wt", encoding="utf-8") as fh:
            for s in self.sections.values():
                fh.write(s.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "StatuteIndex":
        with gzip.open(Path(path) / "statutes.jsonl.gz", "rt", encoding="utf-8") as fh:
            return cls([StatuteSection(**json.loads(line)) for line in fh])
