"""Extract source passages and rerank only the eligible hybrid candidates."""
import re
from ..retrieval.bm25 import tokenize

ISSUES = {
    "bail": r"bail|surety",
    "murder": r"murder|homicide|302\b",
    "narcotics": r"narcotic|charas|heroin|cocaine|cns[a]?",
    "employment": r"employment|service tribunal|reinstat|civil servant|termination|seniority",
    "tenancy": r"tenant|eviction|ejectment|landlord|pagri",
    "family": r"maintenance|dower|khula|divorce|family court",
    "custody": r"custody of|guardian|visitation",
    "property": r"immovable|specific performance|allotment|sale deed",
    "inheritance": r"inheritance|succession|legal heirs",
    "arbitration": r"arbitrat",
    "tax": r"income tax|sales tax|taxpayer|inland revenue",
    "election": r"election|nomination papers|electoral",
    "banking": r"banking|financial institution|financing",
    "contract": r"contract|agreement|breach",
    "company": r"shareholder|winding up|companies act|secp",
    "pension": r"pension|gratuity",
    "acquisition": r"land acquisition|compulsory acquisition",
}
STAGES = {
    "cancellation": r"cancel\w* (?:of )?(?:pre.arrest )?bail|recall of bail",
    "pre-arrest": r"pre.arrest|anticipatory",
    "post-arrest": r"post.arrest|after arrest",
    "conviction appeal": r"conviction|convicted|sentence awarded",
    "acquittal appeal": r"against (?:the )?acquittal|acquittal appeal",
    "revision": r"revision",
    "review": r"review petition",
    "leave": r"leave to appeal",
    "writ": r"writ petition|constitutional petition|article 199",
    "appeal": r"appeal",
    "execution": r"execution|decree holder|judgment debtor",
    "interim": r"interim|injunction|interlocutory",
}
NOISE = re.compile(r"advocate|judgment sheet|date of hearing|justice |counsel for|approved for reporting",re.I)
ORDER = re.compile(r"allow(?:ed)?|dismiss(?:ed)?|remand|set.aside|acquit|grant|refus|directed|disposed|modified|not confirmed|declined|release|cancelled",re.I)
REASON = re.compile(r"because|evidence|failed to|establish|therefore|record|ground|cannot|require|absence|proof|entitled",re.I)


def labels(text, rules):
    return {key for key,rx in rules.items() if re.search(rx,text,re.I)}


def overlap(query, terms):
    return len(query & terms) / max(1,len(query))


def passages(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+",text)
            if len(s)>40 and not NOISE.search(s)]


def rerank(case, hits):
    query = set(tokenize(case.facts))
    issues = labels(case.facts, ISSUES)
    stages = labels(case.facts, STAGES)
    ranked = []
    for hit in hits:
        doc = hit.judgment
        opening = doc.text[:3800]
        evidence = opening + ' ' + hit.best_chunk.text
        topics = labels(evidence, ISSUES)
        posture = labels(doc.case_type+' '+opening, STAGES)
        terms = set(tokenize(evidence))
        score = (0.35*hit.score + 0.25*overlap(issues, topics)
                 + 0.2*overlap(stages, posture) + 0.2*overlap(query, terms))
        ranked.append((score,hit,topics,posture))
    for score,hit,topics,posture in sorted(ranked,key=lambda x:(-x[0],x[1].judgment.doc_id)):
        doc = hit.judgment
        def relevance(sentence):
            return len(query & set(tokenize(sentence))) / (1 + len(sentence)/300)
        facts = passages(doc.text[:5500]) + passages(hit.best_chunk.text)
        analysis = passages(doc.court_analysis or doc.text[-5500:])
        reasons = [s for s in analysis if REASON.search(s)]
        orders = [s for s in passages(doc.text[-2400:]) if ORDER.search(s)]
        fields = dict(
            issue=', '.join(sorted(topics,key=lambda t:(t not in issues,t))[:3]) or doc.legal_area,
            posture=', '.join(sorted(posture,key=lambda t:(t not in stages,t))[:3]) or doc.case_type,
            excerpt=(hit.best_chunk.text if len(hit.best_chunk.text)<=400 else max(facts,key=relevance,default=hit.best_chunk.text))[:1500],
            authority='; '.join(doc.statutes_cited[:2]),
            remedy_granted=doc.remedy_granted or ' '.join(orders[-2:]),
            score=round(score,4),
        )
        if reasons:
            fields['key_holding'] = max(reasons,key=relevance)
        yield hit,fields
