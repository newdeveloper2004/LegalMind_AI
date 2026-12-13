"""Heuristic metadata extraction from raw Pakistani judgment text.

Used when the scraped data does not already carry structured fields. Every extractor
returns an empty value rather than guessing, so the UI can show "not stated".
"""
from __future__ import annotations

import re
from typing import Optional

from ..schemas import Court, Outcome

# Law-report citations, e.g. "PLD 2010 SC 475", "2015 SCMR 1234", "2019 CLC 456",
# "PLD 2012 Lahore 88", "2020 PLC (C.S.) 12", "2011 PCr.LJ 123", "2018 YLR 2345".
_REPORTERS = r"(?:SCMR|CLC|YLR|MLD|PTD|CLD|PLC(?:\s*\(C\.?S\.?\))?|P\.?Cr\.?\s?L\.?J|PCRLJ|NLR|GBLR|PTCL|SBLR|KLR)"
_PLD_FORUM = r"(?:SC|Lahore|Lah\.?|Karachi|Kar\.?|Sindh|Peshawar|Pesh\.?|Quetta|Islamabad|FSC|Supreme\s+Court)"
CITATION_RE = re.compile(
    rf"\b(?:PLD\s+(?:19|20)\d{{2}}\s+{_PLD_FORUM}\s+\d+"
    rf"|(?:19|20)\d{{2}}\s+{_REPORTERS}\s+\d+)\b",
    re.IGNORECASE,
)

# Case numbers, e.g. "Civil Appeal No. 123 of 2015", "W.P. No. 4567/2019", "C.P.L.A. No. 12-K of 2020"
CASE_NO_RE = re.compile(
    r"\b(?:Civil|Criminal|Constitutional|Writ|Regular|First|Second|Intra[- ]Court)?\s*"
    r"(?:Appeal|Petition|Revision|Suit|Original|Misc\.?|C\.?P\.?L\.?A\.?|W\.?P\.?|C\.?A\.?|R\.?F\.?A\.?|C\.?R\.?|I\.?C\.?A\.?)"
    r"\s*No\.?\s*[\w\-]+\s*(?:of|/)\s*(?:19|20)\d{2}",
    re.IGNORECASE,
)

_PARTY_SPLIT = re.compile(r"\s+(?:v\.?|vs\.?|versus)\s+", re.IGNORECASE)
_CASE_NAME_RE = re.compile(
    r"^\s*([A-Z][^\n]{2,120}?)\s+(?:v\.?|vs\.?|versus|VERSUS)\s+([^\n]{2,120}?)\s*$",
    re.MULTILINE,
)

_COURT_PATTERNS = [
    (Court.SCP, re.compile(r"supreme\s+court\s+of\s+pakistan|\bSCMR\b|PLD\s+\d{4}\s+SC\b|in\s+the\s+supreme\s+court", re.I)),
    (Court.LHC, re.compile(r"lahore\s+high\s+court|\bLHC\b|PLD\s+\d{4}\s+Lah", re.I)),
    (Court.IHC, re.compile(r"islamabad\s+high\s+court|\bIHC\b", re.I)),
    (Court.SHC, re.compile(r"(?:high\s+court\s+of\s+sindh|sindh\s+high\s+court|\bSHC\b|PLD\s+\d{4}\s+(?:Kar|Sindh))", re.I)),
]

_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
_DATE_OF_HEARING_RE = re.compile(
    r"date\s+of\s+(?:hearing|decision|judgment|announcement)\s*[:\-]?\s*[^\n]*?\b((?:19|20)\d{2})\b", re.I
)

_OUTCOME_PATTERNS: list[tuple[Outcome, re.Pattern]] = [
    (Outcome.PARTLY_ALLOWED, re.compile(r"\b(?:partly|partially)\s+(?:allowed|accepted|decreed)|allowed\s+(?:partly|partially|in\s+part)", re.I)),
    (Outcome.REMANDED, re.compile(r"\bremand(?:ed)?\b.{0,80}\b(?:for\s+(?:fresh|de\s*novo)|back)|\bcase\s+is\s+remanded|matter\s+is\s+remitted", re.I)),
    (Outcome.ALLOWED, re.compile(
        r"\b(?:appeal|petition|suit|revision|writ\s+petition)s?\s+(?:is|are|stands?)\s+(?:hereby\s+)?"
        r"(?:allowed|accepted|decreed|succeeds?)|\bsuit\s+is\s+decreed|leave\s+(?:to\s+appeal\s+)?is\s+granted"
        r"|converted\s+into\s+appeal\s+and\s+allowed", re.I)),
    (Outcome.DISMISSED, re.compile(
        r"\b(?:appeal|petition|suit|revision|writ\s+petition)s?\s+(?:is|are|stands?)\s+(?:hereby\s+)?"
        r"(?:dismissed|rejected|disposed\s+of\s+as\s+(?:having\s+become\s+)?infructuous|fails?)"
        r"|leave\s+(?:to\s+appeal\s+)?is\s+refused|dismissed\s+in\s+limine", re.I)),
]

_HOLDING_CUES = re.compile(
    r"\b(?:it\s+is\s+(?:well\s+)?settled|we\s+(?:are\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)|hold)"
    r"|held\s+that|it\s+is\s+held|in\s+view\s+of\s+the\s+above|the\s+law\s+is\s+(?:clear|settled)"
    r"|ratio|principle|therefore|consequently|accordingly)\b",
    re.I,
)


def find_citations(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for m in CITATION_RE.finditer(text):
        seen[normalise_citation(m.group(0))] = None
    return list(seen)


def normalise_citation(c: str) -> str:
    c = re.sub(r"\s+", " ", c.strip())
    return c.upper().replace("LAH.", "LAHORE").replace("KAR.", "KARACHI")


def detect_court(text: str, hint: str = "") -> Court:
    head = (hint + "\n" + text[:3000])
    for court, pat in _COURT_PATTERNS:
        if pat.search(head):
            return court
    return Court.OTHER


def detect_year(text: str, citation: str = "") -> Optional[int]:
    if citation:
        m = _YEAR_RE.search(citation)
        if m:
            return int(m.group(1))
    m = _DATE_OF_HEARING_RE.search(text[:5000])
    if m:
        return int(m.group(1))
    years = [int(y) for y in _YEAR_RE.findall(text[:3000])]
    return max(years) if years else None


def detect_case_name(text: str) -> str:
    head = text[:4000]
    m = _CASE_NAME_RE.search(head)
    if m:
        left = re.sub(r"\s+", " ", m.group(1)).strip(" .,:-")
        right = re.sub(r"\s+", " ", m.group(2)).strip(" .,:-")
        return f"{left} v. {right}"[:200]
    return ""


def detect_case_number(text: str) -> str:
    m = CASE_NO_RE.search(text[:4000])
    return re.sub(r"\s+", " ", m.group(0)).strip() if m else ""


def detect_outcome(text: str) -> Outcome:
    """Look at the operative part (end of judgment) first, where the order is pronounced."""
    tail = text[-3000:]
    for scope in (tail, text):
        for outcome, pat in _OUTCOME_PATTERNS:
            if pat.search(scope):
                return outcome
    return Outcome.UNKNOWN


_ABBREV = re.compile(
    r"\b(?:Rs|No|Nos|Mr|Mrs|Ms|Mst|Ltd|Pvt|Co|Corp|Inc|v|vs|etc|S|Ss|Sec|Art|Arts|Cl|Para|Paras|M/s|Messrs|"
    r"Dr|Sr|Jr|Hon|Govt|Deptt|Dept|Vol|p|pp|i\.e|e\.g|viz|cf|Cr|Crl|Civ|C|P|W|R|F|A|J|CJ|Sh|Ch|Pak|Lah|Kar|Isl)\.",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    protected = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    protected = re.sub(r"(\d)\.(\d)", "\\1\x00\\2", protected)  # 15.06.2016, 2.5
    parts = re.split(r"(?<=[.;?!])\s+(?=[A-Z\"(])", protected)
    out = []
    for p in parts:
        p = p.replace("\x00", ".").strip()
        p = re.sub(r"^\(?\d{1,3}[.)]\s+", "", p)  # leading paragraph numbers
        if 60 <= len(p) <= 700:
            out.append(p)
    return out


_NOISE = re.compile(r"\d[\d,/-]{3,}|Rs\.", re.I)


def extractive_holding(text: str, query_terms: set[str] | None = None, max_chars: int = 420) -> str:
    """Pick the sentence most likely to state the ratio: holding cues + overlap with the query,
    penalising sentences that are mostly figures, dates or party particulars."""
    sents = split_sentences(text)
    if not sents:
        return text[:max_chars].strip()
    n = len(sents)
    best, best_score = sents[0], float("-inf")
    for i, s in enumerate(sents):
        score = 3.0 * min(len(_HOLDING_CUES.findall(s)), 2)
        if query_terms:
            toks = set(re.findall(r"[a-z]{4,}", s.lower()))
            score += 0.4 * min(len(toks & query_terms), 6)
        score -= 0.6 * len(_NOISE.findall(s))
        if CITATION_RE.search(s) or re.search(r"\s(?:v\.?|vs\.?|versus)\s", s, re.I):
            score -= 4  # quotes another case: citing it would break BR-5 (not retrieved)
        score += 0.5 * (i / n)  # ratio tends to sit in the latter half
        if not s.rstrip().endswith((".", ";", ":", "!", '"', "”")):
            score -= 2  # cut off at a chunk boundary
        if s.rstrip().endswith("?") or s.lower().startswith("whether"):
            score -= 3  # issue framed as a question, not a holding
        if score > best_score:
            best, best_score = s, score
    return best[:max_chars].rstrip() + ("..." if len(best) > max_chars else "")
