"""Load judgments from the team's data folder into `Judgment` objects.

The scraped data format is not fixed yet, so the loader accepts:
  * .json  (one object or a list of objects)
  * .jsonl (one object per line)
  * .csv   (one row per judgment)
  * .txt / .md (raw judgment text, metadata inferred)
  * .pdf   (text extracted with pypdf, metadata inferred)

Field names are matched through FIELD_ALIASES so that `judgment_text`, `content`,
`body` etc. all work. Missing metadata is filled from the text by `metadata.py`.
"""
from __future__ import annotations

import csv
import re
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..schemas import Court, Judgment, Outcome
from . import metadata as md

log = logging.getLogger(__name__)

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "doc_id": ("doc_id", "id", "_id", "case_id", "judgment_id", "uid"),
    "text": ("text", "judgment_text", "judgment", "full_text", "content", "body", "judgement", "judgement_text", "raw_text"),
    "case_name": ("case_name", "title", "case_title", "name", "parties"),
    "court": ("court", "court_name", "forum"),
    "year": ("year", "decision_year", "judgment_year"),
    "date": ("date", "date_decided", "decision_date", "judgment_date", "date_of_decision", "date_of_hearing"),
    "citation": ("citation", "citations", "reported_as", "reference", "law_report"),
    "case_type": ("case_type",),
    "remedy_granted": ("remedy_granted", "remedy", "relief"),
    "court_analysis": ("court_analysis", "analysis", "reasoning"),
    "statutes_cited": ("statutes_cited", "statutes"),
    "precedents_cited": ("precedents_cited", "cases_cited"),
    "case_number": ("case_number", "case_no", "case_no.", "appeal_no", "petition_no"),
    "judges": ("judges", "bench", "judge", "coram", "author_judge"),
    "legal_area": ("legal_area", "category", "area", "subject"),
    "outcome": ("outcome", "verdict", "result", "disposition", "decision"),
    "source_url": ("source_url", "url", "link", "pdf_url"),
}

_COURT_ALIASES = {
    "scp": Court.SCP, "supreme court": Court.SCP, "supreme court of pakistan": Court.SCP, "sc": Court.SCP,
    "ihc": Court.IHC, "islamabad high court": Court.IHC,
    "lhc": Court.LHC, "lahore high court": Court.LHC, "lahore": Court.LHC,
    "shc": Court.SHC, "sindh high court": Court.SHC, "high court of sindh": Court.SHC, "sindh": Court.SHC,
}


def _get(rec: dict[str, Any], key: str) -> Any:
    lower = {k.lower().strip(): v for k, v in rec.items()}
    for alias in FIELD_ALIASES[key]:
        if alias in lower and lower[alias] not in (None, "", []):
            return lower[alias]
    return None


def _coerce_court(value: Any, text: str) -> Court:
    if isinstance(value, str):
        v = value.lower().strip()
        if v in _COURT_ALIASES:
            return _COURT_ALIASES[v]
        for k, c in _COURT_ALIASES.items():
            if len(k) > 3 and k in v:
                return c
    return md.detect_court(text, hint=str(value or ""))


def _coerce_outcome(value: Any, text: str) -> Outcome:
    if isinstance(value, str) and value.strip():
        v = value.lower()
        if "part" in v or "modif" in v:
            return Outcome.PARTLY_ALLOWED
        if "remand" in v or "remit" in v:
            return Outcome.REMANDED
        if any(w in v for w in ("allow", "accept", "decree", "grant", "success", "acquit")):
            return Outcome.ALLOWED
        if any(w in v for w in ("dismiss", "reject", "refus", "fail", "convict")):
            return Outcome.DISMISSED
    return md.detect_outcome(text)


def _coerce_year(rec: dict[str, Any], text: str, citation: str) -> int | None:
    for key in ("year", "date"):
        v = _get(rec, key)
        if v is None:
            continue
        m = md._YEAR_RE.search(str(v))
        if m:
            return int(m.group(1))
    return md.detect_year(text, citation)


def record_to_judgment(rec: dict[str, Any], source_file: str = "", fallback_id: str = "") -> Judgment | None:
    text = _get(rec, "text")
    if isinstance(text, list):
        text = "\n".join(map(str, text))
    if not text or len(str(text).strip()) < 200:
        return None
    text = str(text)

    citation = _get(rec, "citation")
    if isinstance(citation, list):
        citation = "; ".join(map(str, citation))
    citation = re.sub(r"\s+", " ", str(citation or "")).strip()
    if citation:
        found = md.find_citations(citation)
        if found:
            citation = found[0]
    if not citation:
        # The judgment's own report citation usually appears in the header.
        head_cites = md.find_citations(text[:1500])
        citation = head_cites[0] if head_cites else md.detect_case_number(text)

    judges = _get(rec, "judges") or []
    if isinstance(judges, str):
        judges = [j.strip() for j in judges.replace(";", ",").split(",") if j.strip()]

    def _list(key: str) -> list[str]:
        v = _get(rec, key) or []
        if isinstance(v, str):
            v = [x.strip() for x in v.replace(";", ",").split(",") if x.strip()]
        return list(dict.fromkeys(str(x) for x in v))

    doc_id = str(_get(rec, "doc_id") or fallback_id or hashlib.sha1(text[:5000].encode()).hexdigest()[:16])
    return Judgment(
        doc_id=doc_id,
        case_name=str(_get(rec, "case_name") or md.detect_case_name(text) or "").strip(),
        court=_coerce_court(_get(rec, "court"), text),
        year=_coerce_year(rec, text, citation),
        citation=citation,
        judges=list(judges),
        legal_area=str(_get(rec, "legal_area") or ""),
        case_type=str(_get(rec, "case_type") or ""),
        outcome=_coerce_outcome(_get(rec, "outcome"), text),
        verdict_raw=str(_get(rec, "outcome") or ""),
        remedy_granted=str(_get(rec, "remedy_granted") or ""),
        court_analysis=str(_get(rec, "court_analysis") or ""),
        statutes_cited=_list("statutes_cited"),
        precedents_cited=_list("precedents_cited"),
        text=text,
        source_url=str(_get(rec, "source_url") or ""),
        source_file=source_file,
    )


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install pypdf to ingest PDF judgments") from e
    reader = PdfReader(str(path))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        import gzip

        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def _records_from_file(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".gz":
        suffix = Path(path.stem).suffix.lower()
    if suffix == ".json":
        with _open_text(path) as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            # either a single judgment or a wrapper like {"data": [...]}
            inner = next((v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), None)
            yield from (inner if inner is not None else [data])
        elif isinstance(data, list):
            yield from (r for r in data if isinstance(r, dict))
    elif suffix == ".jsonl":
        with _open_text(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        log.warning("bad JSON line in %s", path)
    elif suffix == ".csv":
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        with _open_text(path) as fh:
            yield from csv.DictReader(fh)
    elif suffix in (".txt", ".md"):
        yield {"text": path.read_text(encoding="utf-8", errors="replace"), "id": path.stem}
    elif suffix == ".pdf":
        yield {"text": _read_pdf(path), "id": path.stem}


SUPPORTED = {".json", ".jsonl", ".csv", ".txt", ".md", ".pdf", ".gz"}


def iter_judgments(paths: Iterable[str | Path]) -> Iterator[Judgment]:
    seen: set[str] = set()
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
        for f in files:
            try:
                for i, rec in enumerate(_records_from_file(f)):
                    j = record_to_judgment(rec, source_file=str(f), fallback_id=f"{f.stem}-{i}")
                    if j is None or j.doc_id in seen:
                        continue
                    seen.add(j.doc_id)
                    yield j
            except Exception as e:  # keep going on a bad file
                log.warning("skipping %s: %s", f, e)


def load_judgments(*paths: str | Path) -> list[Judgment]:
    return list(iter_judgments(paths))
