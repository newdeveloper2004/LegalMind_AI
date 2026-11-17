"""Cleaning and rule-based information extraction for Pakistani judgments."""

import re
from collections import Counter
from datetime import datetime

# --------------------------------------------------------------------------
# Trigger phrases for argument / analysis extraction
# --------------------------------------------------------------------------
PETITIONER_TRIGGERS = [
    "it is contended",
    "learned counsel submits",
    "arguments of the petitioner",
    "on behalf of the appellant",
    "the petitioner argues",
    "counsel for the petitioner",
    # common variants in Pakistani judgments
    "learned counsel for the appellant",
    "learned counsel for the petitioner",
    "on behalf of the petitioner",
]
RESPONDENT_TRIGGERS = [
    "on behalf of the respondent",
    "learned counsel for the respondent",
    "arguments of the respondent",
    "the respondent contends",
    "counsel for the respondent submits",
    "learned law officer",
    "learned deputy prosecutor general",
    "learned additional prosecutor general",
    "learned assistant attorney general",
]
ANALYSIS_TRIGGERS = [
    "we have heard",
    "we are of the view",
    "this court is of the opinion",
    "after careful consideration",
    "having considered the arguments",
    "we have considered",
    "in our view",
    "i have heard",
    "heard and record perused",
    "i have considered",
]

# --------------------------------------------------------------------------
# Citation / statute patterns
# --------------------------------------------------------------------------
REPORTERS = r"(?:PLD|SCMR|MLD|PTD|CLC|CLD|YLR|PLC|PCr\.?\s?LJ|P\s?Cr\.?\s?L\.?\s?J|NLR|GBLR|KLR)"
CITATION_PATTERNS = [
    re.compile(r"\b(?:PLD|SCMR|MLD|PTD|CLC)\s+\d{4}\s+\w+\s+\d+"),           # PLD 2019 SC 663
    re.compile(r"\b(?:19|20)\d{2}\s+" + REPORTERS + r"\s+\d+"),                # 2019 SCMR 663
    re.compile(r"\b(?:19|20)\d{2}\s+(?:LHC|SHC|IHC|PHC|BHC|SCP)\s+(?:[A-Z]{3}\s+)?\d+"),  # 2023 LHC 7605
]
PRECEDENT_PATTERNS = [
    re.compile(r"\b(?:PLD|SCMR|MLD|CLC|PTD|CLD|YLR|PLC)\s+\d{4}\s+\w+\s+\d+"),
    re.compile(r"\b\d{4}\s+" + REPORTERS + r"\s+\d+"),
]

STATUTE_LEADING_NOISE = {
    "the", "under", "in", "of", "and", "section", "sections", "article", "articles",
    "per", "see", "vide", "said", "this", "that", "learned", "by", "with", "to",
    "from", "for", "a", "an", "as", "at", "on", "or", "is", "was", "be", "it",
}
STATUTE_PATTERNS = [
    # multi-word law names: "Code of Civil Procedure, 1908", "Contract Act, 1872"
    re.compile(r"\b((?:[A-Z][\w'’.\-]*\s+(?:of\s+|and\s+|for\s+|the\s+|on\s+)?){1,7})"
               r"(Act|Ordinance|Order|Code|Regulations?|Rules)\s*,?\s*(\d{4})\b"),
    re.compile(r"[A-Z][a-z]+\s+Act\s*,?\s*\d{4}"),
    re.compile(r"[A-Z][a-z]+\s+Ordinance\s*,?\s*\d{4}"),
    re.compile(r"[Ss]ection\s+\d+[A-Z]?\s+of\s+the\s+[A-Z][a-z]+\s+Act"),
    re.compile(r"Article\s+\d+[A-Z]?\s+of\s+the\s+Constitution"),
]
STATUTE_ABBREVIATIONS = {
    r"\bP\.?P\.?C\.?\b": "Pakistan Penal Code 1860",
    r"\bCr\.?P\.?C\.?\b": "Code of Criminal Procedure 1898",
    r"\bC\.?P\.?C\.?\b": "Code of Civil Procedure 1908",
    r"\bQanun-e-Shahadat\b": "Qanun-e-Shahadat Order 1984",
}

# --------------------------------------------------------------------------
# Case-type and verdict rules
# --------------------------------------------------------------------------
CASE_TYPE_KEYWORDS = [
    ("Land and Property", ["land", "property", "plot", "khasra", "mutation", "agricultural",
                           "zameen", "makan", "baithak", "possession", "tenant", "ejectment",
                           "pre-emption", "khewat"]),
    ("Family Law", ["divorce", "khula", "custody", "maintenance", "mehr", "dower", "marriage",
                    "nikah", "talaq", "inheritance", "guardian", "minor", "family court"]),
    ("Employment Dispute", ["termination", "dismissal from service", "service", "employee",
                            "workman", "reinstatement", "salary", "wages", "pension",
                            "service tribunal", "seniority", "promotion"]),
    ("Criminal Matter", ["murder", "theft", "robbery", "fir", "f.i.r", "accused", "bail",
                         "conviction", "acquittal", "offence", "ppc", "p.p.c", "cr.p.c",
                         "criminal", "crl", "narcotics", "the state"]),
    ("Commercial Dispute", ["contract", "agreement", "company", "payment", "damages", "breach",
                            "cheque", "bank", "finance", "recovery", "banking court", "loan"]),
    ("Constitutional Petition", ["fundamental rights", "article 199", "writ", "constitutional",
                                 "mandamus", "certiorari", "const. p", "constitution petition"]),
    ("Consumer Dispute", ["consumer", "defective", "goods", "service", "compensation", "utility"]),
    ("Tax and Revenue", ["tax", "income tax", "sales tax", "fbr", "assessment", "refund",
                         "penalty", "revenue", "customs", "commissioner inland revenue", "duty"]),
    ("Writ Petition", ["writ", "article 199", "high court direction", "mandamus", "w.p", "misc. writ"]),
]
CASE_TYPE_ORDER = [name for name, _ in CASE_TYPE_KEYWORDS]

ALLOWED_VERDICTS = [
    "Appeal Allowed", "Appeal Dismissed", "Petition Accepted", "Petition Dismissed",
    "Case Remanded", "Acquitted", "Convicted", "Order Modified", "Unknown",
]

_APPEAL = r"\b(?:appeals?|i\.?c\.?a\.?s?|r\.?f\.?a\.?|revisions?|references?)\b"
_PETITION = r"\b(?:petitions?|writ|applications?|suits?|bail)\b"
_SAME_SENTENCE = r"[^.]{0,120}?"
# Evaluated in this order; the first matching rule wins.
VERDICT_RULES = [
    ("Order Modified", [r"\bmodified\b", r"partially allowed", r"partly allowed", r"partly accepted"]),
    ("Case Remanded", [r"\bremanded\b(?!\s+(?:to|in)\s+(?:judicial|police|physical))",
                       r"\bremand(?:ed)?\s+back\b", r"\bsent back\b", r"\bremitted\b"]),
    ("Appeal Dismissed", [r"appeal is dismissed", r"appeal dismissed", r"dismissed accordingly",
                          _APPEAL + _SAME_SENTENCE + r"\bdismissed\b"]),
    ("Petition Dismissed", [r"petition is dismissed", r"petition dismissed",
                            _PETITION + _SAME_SENTENCE + r"\bdismissed\b"]),
    ("Acquitted", [r"\bacquitted\b", r"\bacquittal\b"]),
    ("Appeal Allowed", [r"appeal is allowed", r"appeal allowed", r"allowed accordingly",
                        _APPEAL + _SAME_SENTENCE + r"\b(?:allowed|accepted)\b"]),
    ("Petition Accepted", [r"petition is accepted", r"petition accepted",
                           _PETITION + _SAME_SENTENCE + r"\b(?:allowed|accepted|granted)\b",
                           r"\ballowed\b"]),
    ("Convicted", [r"\bconvicted\b", r"conviction maintained", r"conviction (?:is|are) upheld"]),
]
VERDICT_RULES = [(label, [re.compile(p) for p in pats]) for label, pats in VERDICT_RULES]

REMEDY_PATTERNS = re.compile(
    r"(set aside|set-aside|directed to|is hereby|are hereby|decree(?:d)?|compensation|"
    r"acquitted|reinstate|remanded|quashed|declared|restored|released forthwith|"
    r"refund|costs? of)", re.I)

LEGAL_KEYWORDS = {
    "contract": ["contract", "agreement", "breach", "damages", "consideration", "specific performance",
                 "indemnity", "guarantee"],
    "criminal": ["murder", "bail", "fir", "accused", "conviction", "acquittal", "sentence",
                 "prosecution", "offence", "narcotics", "evidence"],
    "property": ["property", "land", "possession", "mutation", "tenancy", "ejectment", "rent",
                 "pre-emption", "sale deed", "title"],
    "family": ["marriage", "divorce", "khula", "dower", "maintenance", "custody", "guardian",
               "inheritance"],
    "employment": ["service", "employee", "termination", "reinstatement", "pension", "salary",
                   "seniority", "promotion", "wages"],
    "constitutional": ["fundamental rights", "writ", "article 199", "jurisdiction", "due process",
                       "discrimination", "constitution"],
    "tax": ["income tax", "sales tax", "assessment", "customs", "refund", "penalty", "revenue"],
    "commercial": ["bank", "finance", "company", "cheque", "recovery", "loan", "insurance",
                   "arbitration"],
    "procedure": ["limitation", "res judicata", "decree", "injunction", "appeal", "revision",
                  "review", "remand", "jurisdiction"],
}

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_URDU = re.compile(r"[؀-ۿ]")
PRIVATE_USE = re.compile(r"[-]")


def _kw_regex(keyword):
    return re.compile(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])")


_CASE_TYPE_REGEX = [(name, [_kw_regex(k) for k in kws]) for name, kws in CASE_TYPE_KEYWORDS]
_KEYWORD_REGEX = {k: _kw_regex(k) for kws in LEGAL_KEYWORDS.values() for k in kws}


def normalize_date(value):
    """Parse the date formats used by Pakistani court portals into YYYY-MM-DD."""
    if not value:
        return ""
    s = str(value).strip()
    m = re.search(r"(\d{1,2})[-./ ]([A-Za-z]{3,9})[-./, ]+(\d{2,4})", s)
    if m and m.group(2)[:3].lower() in _MONTHS:
        day, month, year = int(m.group(1)), _MONTHS[m.group(2)[:3].lower()], int(m.group(3))
    else:
        m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]{3,9}),?\s+(\d{4})", s)
        if m and m.group(2)[:3].lower() in _MONTHS:
            day, month, year = int(m.group(1)), _MONTHS[m.group(2)[:3].lower()], int(m.group(3))
        else:
            m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
            if m:
                year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
            else:
                m = re.search(r"(\d{1,2})[-./](\d{1,2})[-./](\d{2,4})", s)
                if not m:
                    return ""
                day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if year < 100:
        year += 2000 if year < 50 else 1900
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return ""


class TextCleaner:
    # ------------------------------------------------------------------ clean
    def clean_judgment_text(self, text):
        if not text:
            return ""
        text = text.replace("\r", "")
        # Private-use code points are unmapped legacy-font glyphs (e.g. InPage Urdu), not text
        text = PRIVATE_USE.sub("", text)
        text = re.sub(r"\n?--- PAGE \d+ ---\n?", "\n\n", text)
        lines = [ln.strip() for ln in text.split("\n")]
        counts = Counter(ln for ln in lines if ln)
        kept = []
        for ln in lines:
            if not ln:
                kept.append("")
                continue
            if ln.isdigit() or re.fullmatch(r"(?i)p\s?a\s?g\s?e\s*[|:]?\s*\d+(\s*of\s*\d+)?", ln):
                continue
            if len(ln) < 4:
                continue
            if counts[ln] > 5:          # running headers/footers
                continue
            kept.append(re.sub(r"[ \t ]+", " ", ln))
        text = self._reflow(kept)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _reflow(lines):
        """Join PDF hard-wrapped lines back into paragraphs."""
        paragraphs, buf = [], ""
        for ln in lines:
            if not ln:
                if buf and re.search(r"[.:;?!”\"')]$", buf):
                    paragraphs.append(buf)
                    buf = ""
                continue
            starts_new = re.match(r"^(\d{1,3}\.|\(\w{1,4}\)|[ivx]{1,5}\)|Provided|Explanation)\s", ln)
            if not buf:
                buf = ln
            elif starts_new and re.search(r"[.:;”\"]$", buf):
                paragraphs.append(buf)
                buf = ln
            elif buf.endswith("-") and ln[:1].islower():
                buf = buf[:-1] + ln
            else:
                buf = buf + " " + ln
        if buf:
            paragraphs.append(buf)
        return "\n\n".join(paragraphs)

    # -------------------------------------------------------------- sections
    @staticmethod
    def _extract_after(text, triggers, stop_triggers=(), max_words=2000, skip_header_chars=600):
        if not text:
            return ""
        low = text.lower()
        hits = []
        for trig in triggers:
            idx = low.find(trig, skip_header_chars)
            if idx < 0:
                idx = low.find(trig)
            if idx >= 0:
                hits.append(idx)
        if not hits:
            return ""
        start = min(hits)
        sentence_start = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
        if sentence_start >= 0 and start - sentence_start < 300:
            start = sentence_start + 1
        segment = text[start:]
        lseg = segment.lower()
        ends = [lseg.find(t, 200) for t in stop_triggers]
        ends = [e for e in ends if e > 0]
        if ends:
            segment = segment[:min(ends)]
        return " ".join(segment.split()[:max_words])

    def extract_petitioner_arguments(self, text):
        return self._extract_after(text, PETITIONER_TRIGGERS, RESPONDENT_TRIGGERS + ANALYSIS_TRIGGERS)

    def extract_respondent_arguments(self, text):
        return self._extract_after(text, RESPONDENT_TRIGGERS, ANALYSIS_TRIGGERS)

    def extract_court_analysis(self, text):
        return self._extract_after(text, ANALYSIS_TRIGGERS)

    def extract_remedy(self, text, tail_chars=1500):
        """Sentences from the operative part of the judgment that state the relief."""
        if not text:
            return ""
        tail = text[-tail_chars:]
        sentences = re.split(r"(?<=[.])\s+", tail)
        hits = [s.strip() for s in sentences if REMEDY_PATTERNS.search(s) and len(s.split()) >= 4]
        return " ".join(hits[-3:])

    # ------------------------------------------------------------- citations
    def extract_citation(self, text):
        if not text:
            return ""
        for pat in CITATION_PATTERNS:
            m = pat.search(text)
            if m:
                return " ".join(m.group(0).split())
        return ""

    def extract_statutes_cited(self, text):
        if not text:
            return []
        found = []
        for pat in STATUTE_PATTERNS:
            for m in pat.finditer(text):
                name = " ".join(m.group(0).replace(",", " ").split())
                words = name.split()
                while words and words[0].lower() in STATUTE_LEADING_NOISE and not name.startswith(("Section", "Article")):
                    words = words[1:]
                name = " ".join(words)
                if len(name.split()) >= 2:
                    found.append(name)
        for pat, full in STATUTE_ABBREVIATIONS.items():
            if re.search(pat, text):
                found.append(full)
        # drop entries that are a suffix of a longer entry ("Act 1872" inside "Contract Act 1872")
        unique = list(dict.fromkeys(found))
        result = [s for s in unique
                  if not any(o != s and o.endswith(" " + s) for o in unique)]
        return result[:60]

    def extract_precedents_cited(self, text):
        if not text:
            return []
        found = []
        for pat in PRECEDENT_PATTERNS:
            found.extend(" ".join(m.group(0).split()) for m in pat.finditer(text))
        return list(dict.fromkeys(found))

    # -------------------------------------------------------- classification
    def classify_case_type(self, text, title):
        title_l = (title or "").lower()
        head = (text or "")[:500].lower()

        def score(window, title_weight=2):
            scores = {}
            for name, regexes in _CASE_TYPE_REGEX:
                s = sum(title_weight for r in regexes if r.search(title_l))
                s += sum(1 for r in regexes if r.search(window))
                if s:
                    scores[name] = s
            return scores

        scores = score(head)
        if not scores:  # header boilerplate only - look further into the judgment
            scores = score((text or "")[:5000].lower())
        if not scores:
            return "Civil Dispute"
        best = max(scores.values())
        return next(name for name in CASE_TYPE_ORDER if scores.get(name) == best)

    def classify_verdict(self, text):
        if not text:
            return "Unknown"
        for window in (1000, 3000, 6000):
            tail = text[-window:].lower()
            for label, regexes in VERDICT_RULES:
                if any(r.search(tail) for r in regexes):
                    return label
        return "Unknown"

    # ------------------------------------------------------------- metadata
    def extract_judges(self, text):
        if not text:
            return ""
        name = r"[A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,5}"
        patterns = [
            re.compile(r"(?:Hon'?ble\s+)?(?:Mr\.|Mrs\.|Ms\.|Miss)?\s*Justice\s+(" + name + ")"),
            re.compile(r"\bJ\.\s+(" + name + ")"),
            re.compile(r"(" + name + r"),?\s+(?:C\.)?J\.\s*[-–—:]"),
        ]
        stop = {"Judge", "Judges", "Before", "Appellant", "Appellants", "Petitioner", "Petitioners",
                "Respondent", "Respondents", "Date", "And", "The", "Through", "Present", "Versus"}
        for window in (500, 2000):
            head = text[:window]
            names = []
            for pat in patterns:
                for m in pat.finditer(head):
                    tokens = []
                    for tok in m.group(1).split():
                        if tok in stop:
                            break
                        tokens.append(tok)
                    if len(tokens) >= 2:
                        names.append(" ".join(tokens).rstrip(".,"))
            names = list(dict.fromkeys(names))
            if names:
                return ", ".join("Justice " + n if not n.startswith("Justice") else n for n in names)
        return ""

    def extract_year(self, text, url):
        year_re = re.compile(r"(?<!\d)(19[4-9]\d|20[0-4]\d)(?!\d)")
        m = year_re.search(url or "")
        if m:
            return int(m.group(1))
        citation = self.extract_citation(text or "")
        m = year_re.search(citation)
        if m:
            return int(m.group(1))
        date = self.extract_date_decided(text or "")
        return int(date[:4]) if date else None

    def extract_date_decided(self, text):
        if not text:
            return ""
        patterns = [
            r"Date\s+of\s+(?:decision|judgment|judgement|order|announcement|short order)\s*[:.\-]*\s*([^\n]{6,30})",
            r"(?:Announced|Pronounced|Decided)\s+(?:in\s+(?:the\s+)?open\s+court\s+)?on\s*[:.\-]*\s*([^\n]{6,30})",
            r"Date\s+of\s+hearing\s*[:.\-]*\s*([^\n]{6,30})",
        ]
        for pat in patterns:
            for m in re.finditer(pat, text, re.I):
                date = normalize_date(m.group(1))
                if date:
                    return date
        return ""

    def detect_language(self, text):
        chars = [c for c in (text or "") if not c.isspace()]
        if not chars:
            return "English"
        ratio = sum(1 for c in chars if _URDU.match(c)) / len(chars)
        if ratio > 0.10:
            return "Urdu"
        if ratio >= 0.01:
            return "Mixed"
        return "English"

    def extract_keywords(self, text, n=8, vocabulary=None):
        """Top-n vocabulary terms by frequency. `vocabulary` overrides the default list."""
        low = (text or "").lower()
        regexes = _KEYWORD_REGEX if vocabulary is None else {k: _kw_regex(k) for k in vocabulary}
        counts = Counter()
        for kw, rx in regexes.items():
            c = len(rx.findall(low))
            if c:
                counts[kw] = c
        return [kw for kw, _ in counts.most_common(n)]
