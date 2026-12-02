"""Turn a citizen's everyday wording into a legal search query.

Statutes and judgments say "employer", "wages", "dismissal", "ejectment"; people say "boss", "not paying me",
"fired", "kicked out". The search (and the reranker's relevance gate) works much better on legal terms, e.g.
"my boss is not paying me" scores 0.05 with the reranker against Payment of Wages Act s.15, "my employer is not
paying my wages" 0.36. Two layers:
  * expand(): a small everyday -> legal vocabulary (always on, no model needed)
  * SEARCH_SYSTEM: the base model rewrites the question as a formal search query (when the model server is up)
The user's own question still goes to the answering model; only retrieval uses the search query.
"""

import re

SEARCH_SYSTEM = ("Rewrite the user's question as ONE short formal search query for Pakistani law, using the legal "
                 "terms a statute or judgment would use (for example: employer, wages, dismissal from service, "
                 "tenant, eviction, bail, FIR, dissolution of marriage, khula, maintenance, inheritance). Keep every "
                 "fact that matters. Output only the query.")

# (pattern in the user's words, legal terms to add)
VOCAB = [
    (r"\b(boss|manager|owner|company|factory|employer|seth)\b", "employer"),
    (r"\b(not pa(y|id)|unpaid|salary|pay(ing)? me|wages?|pay ?check|dues)\b", "wages payment of wages delay deduction"),
    (r"\b(fired|sacked|terminated|kicked out of (my )?job|lost my job|removed from (my )?job|laid off)\b",
     "dismissal termination of employment"),
    (r"\b(overtime|working hours|leave|holiday)\b", "working hours leave employee"),
    (r"\b(landlord|owner of (the )?house|rent|tenant|kiraya|evict|vacate|kicked out of (the )?house)\b",
     "landlord tenant rent eviction ejectment"),
    (r"\b(deposit|advance)\b", "security deposit refund"),
    (r"\b(police|arrest(ed)?|custody|fir|thana|lock-?up)\b", "arrest police FIR custody"),
    (r"\b(bail|zamanat)\b", "bail"),
    (r"\b(divorce|talaq|khula|husband|wife|marriage|nikah)\b", "marriage dissolution of marriage"),
    (r"\b(maintenance|nafaqa|kharcha|child support)\b", "maintenance"),
    (r"\b(custody of (my )?(child|children|son|daughter)|guardian)\b", "custody guardianship of minor"),
    (r"\b(dowry|jahez|dahej)\b", "dowry articles"),
    (r"\b(inherit|inheritance|will|father'?s property|virasat|share in property)\b", "inheritance succession legal heirs"),
    (r"\b(cheque|check) (bounced|bounce|dishonou?red)\b", "dishonour of cheque 489-F"),
    (r"\b(harass(ed|ment)?|stalk|blackmail)\b", "harassment"),
    (r"\b(cheat(ed)?|fraud|scam(med)?|took my money)\b", "cheating fraud"),
    (r"\b(land|plot|house) (was )?(taken|occupied|grabbed)|qabza\b", "illegal dispossession property"),
    (r"\b(consumer|defective|refund|warranty)\b", "consumer protection"),
    (r"\b(murder|killed)\b", "qatl"),
    (r"\b(fight|beat(en)?|hit me|injur(ed|y))\b", "hurt"),
]
_VOCAB = [(re.compile(p, re.I), t) for p, t in VOCAB]


def expand(question):
    """question + the legal terms it implies (deduplicated)."""
    add = []
    for pat, terms in _VOCAB:
        if pat.search(question):
            add.extend(t for t in terms.split() if t.lower() not in question.lower() and t not in add)
    return f"{question} ({' '.join(add)})" if add else question
