"""Keyword-based legal area and jurisdiction classification."""

import re
from collections import Counter

LEGAL_AREAS = [
    "Contract Law", "Criminal Law", "Civil Procedure", "Property Law", "Tenancy Law",
    "Employment Law", "Corporate Law", "Tax Law", "Data Protection", "Family Law",
    "Evidence Law", "Constitutional Law", "Consumer Law", "Other",
]

AREA_KEYWORDS = {
    "Contract Law": ["contract", "agreement", "promise", "promisor", "promisee", "consideration",
                     "breach", "indemnity", "guarantee", "bailment", "pledge", "agent", "principal",
                     "specific performance", "sale of goods", "partnership", "negotiable instrument",
                     "cheque", "bill of exchange", "arbitration", "arbitrator"],
    "Criminal Law": ["offence", "punishment", "imprisonment", "fine", "accused", "murder", "qatl",
                     "theft", "robbery", "dacoity", "hurt", "bail", "police", "investigation",
                     "magistrate", "sessions", "conviction", "acquittal", "terrorism", "fir",
                     "cognizable", "prosecution", "criminal"],
    "Civil Procedure": ["suit", "decree", "plaint", "written statement", "appeal", "revision",
                        "review", "execution", "injunction", "summons", "res judicata", "limitation",
                        "civil court", "jurisdiction", "pleading", "court fee", "attachment"],
    "Property Law": ["immovable property", "transfer", "mortgage", "lease", "sale deed", "gift",
                     "easement", "mutation", "land revenue", "registration", "title", "possession",
                     "pre-emption", "khasra", "stamp duty", "instrument"],
    "Tenancy Law": ["tenant", "landlord", "rent", "ejectment", "tenancy", "premises", "rent controller"],
    "Employment Law": ["workman", "worker", "employer", "employee", "wages", "factory", "trade union",
                       "industrial dispute", "termination", "gratuity", "old-age benefit",
                       "compensation for injury", "labour", "collective bargaining", "service"],
    "Corporate Law": ["company", "companies", "director", "shareholder", "share capital", "securities",
                      "commission", "memorandum", "articles of association", "winding up",
                      "registrar of companies", "debenture", "listed company"],
    "Tax Law": ["tax", "taxable", "assessment", "income tax", "sales tax", "excise", "duty", "taxpayer",
                "withholding", "commissioner", "refund", "customs", "levy", "tax year"],
    "Data Protection": ["personal data", "data subject", "data controller", "processing of data",
                        "privacy", "electronic", "information system", "cyber", "unauthorized access"],
    "Family Law": ["marriage", "nikah", "divorce", "talaq", "khula", "dower", "mehr", "maintenance",
                   "guardian", "minor", "custody", "wife", "husband", "family court", "dissolution of marriage",
                   "polygamy", "arbitration council", "ward"],
    "Evidence Law": ["evidence", "witness", "testimony", "presumption", "burden of proof", "admission",
                     "confession", "document", "relevancy", "examination-in-chief", "cross-examination"],
    "Constitutional Law": ["constitution", "fundamental right", "article", "parliament", "majlis-e-shoora",
                           "president", "prime minister", "federation", "province", "high court",
                           "supreme court", "writ", "governor", "senate", "national assembly"],
    "Consumer Law": ["consumer", "defective", "manufacturer", "product", "trader", "consumer court",
                     "unfair trade", "warranty", "service provider"],
}

# Acts whose subject matter is unambiguous: every section of these Acts is
# assigned this area instead of being classified independently.
ACT_AREA_OVERRIDES = {
    "contract act": "Contract Law",
    "specific relief act": "Contract Law",
    "sale of goods act": "Contract Law",
    "partnership act": "Contract Law",
    "negotiable instruments act": "Contract Law",
    "arbitration act": "Contract Law",
    "penal code": "Criminal Law",
    "code of criminal procedure": "Criminal Law",
    "anti-terrorism act": "Criminal Law",
    "prevention of electronic crimes act": "Data Protection",
    "personal data protection": "Data Protection",
    "code of civil procedure": "Civil Procedure",
    "limitation act": "Civil Procedure",
    "qanun-e-shahadat": "Evidence Law",
    "evidence act": "Evidence Law",
    "transfer of property act": "Property Law",
    "registration act": "Property Law",
    "stamp act": "Property Law",
    "land revenue act": "Property Law",
    "rent restriction": "Tenancy Law",
    "tenancy": "Tenancy Law",
    "payment of wages act": "Employment Law",
    "industrial relations act": "Employment Law",
    "employees old-age benefits act": "Employment Law",
    "factories act": "Employment Law",
    "workmen compensation act": "Employment Law",
    "workmen's compensation act": "Employment Law",
    "companies act": "Corporate Law",
    "securities and exchange commission": "Corporate Law",
    "secp act": "Corporate Law",
    "income tax ordinance": "Tax Law",
    "sales tax act": "Tax Law",
    "federal excise act": "Tax Law",
    "customs act": "Tax Law",
    "muslim family laws ordinance": "Family Law",
    "dissolution of muslim marriages act": "Family Law",
    "guardians and wards act": "Family Law",
    "guardian and wards act": "Family Law",
    "family courts act": "Family Law",
    "child marriage restraint act": "Family Law",
    "consumer protection act": "Consumer Law",
    "constitution": "Constitutional Law",
}

JURISDICTION_KEYWORDS = {
    "Punjab": ["punjab", "lahore", "rawalpindi", "multan", "faisalabad", "gujranwala", "bahawalpur",
               "sargodha", "sialkot", "sahiwal", "dera ghazi khan", "lahore high court"],
    "Sindh": ["sindh", "karachi", "hyderabad", "sukkur", "larkana", "mirpur khas", "mirpurkhas",
              "sindh high court", "high court of sindh"],
    "KPK": ["khyber pakhtunkhwa", "kpk", "k.p.k", "nwfp", "n.w.f.p", "peshawar", "abbottabad", "mardan",
            "swat", "bannu", "dera ismail khan", "mingora", "peshawar high court"],
    "Balochistan": ["balochistan", "baluchistan", "quetta", "gwadar", "turbat", "sibi", "balochistan high court"],
    "Federal": ["islamabad", "federal government", "federation of pakistan", "islamabad capital territory",
                "islamabad high court", "federal shariat court", "ministry of"],
}


def _rx(keyword):
    return re.compile(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])")


_AREA_RX = {area: [_rx(k) for k in kws] for area, kws in AREA_KEYWORDS.items()}
_JUR_RX = {j: [_rx(k) for k in kws] for j, kws in JURISDICTION_KEYWORDS.items()}


class LegalClassifier:
    def area_for_act(self, act_name):
        """Return the fixed legal area for a well-known Act, or None."""
        name = (act_name or "").lower()
        for key, area in ACT_AREA_OVERRIDES.items():
            if key in name:
                return area
        return None

    def classify_legal_area(self, text, title="", use_act_overrides=True):
        """Classify by keyword frequency; words in `title` count five times.

        With use_act_overrides, a `title` naming a well-known Act decides the
        area outright (used for statutes; judgments pass False).
        """
        override = self.area_for_act(title) if title and use_act_overrides else None
        if override:
            return override
        low = (text or "").lower()
        title_l = (title or "").lower()
        scores = Counter()
        for area, regexes in _AREA_RX.items():
            for rx in regexes:
                hits = len(rx.findall(low)) + 5 * len(rx.findall(title_l))
                if hits:
                    scores[area] += hits
        if not scores:
            return "Other"
        # "article"/"court" are so common that constitutional law needs a clear lead
        best, best_score = scores.most_common(1)[0]
        if best == "Constitutional Law" and len(scores) > 1:
            runner, runner_score = scores.most_common(2)[1]
            if best_score < 2 * runner_score:
                return runner
        return best

    def classify_jurisdiction(self, text):
        low = (text or "").lower()
        scores = Counter()
        for jur, regexes in _JUR_RX.items():
            for rx in regexes:
                scores[jur] += len(rx.findall(low))
        scores = +scores
        if not scores:
            return "National"
        return scores.most_common(1)[0][0]
