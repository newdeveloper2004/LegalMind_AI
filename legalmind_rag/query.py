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


# Common citizen problems -> the core provisions any answer should rest on. Search alone can miss them because a
# statute is written very differently from a question ("I was beaten" vs "Whoever causes shajjah..."), so these
# are always added as candidates (they still have to pass the reranker to be shown first).
TOPICS = [
    (r"\b(beat(en)?|hit|slap(ped)?|punch(ed)?|attack(ed)?|assault(ed)?|injur(ed|y|ies)|hurt|wound(ed)?|tortur(e|ed)|"
     r"clubs?|sticks?|maar)\b",
     ["Section 337A PPC", "Section 337F PPC", "Section 337L PPC", "Section 352 PPC", "Section 154 CrPC",
      "Section 22A CrPC"]),
    (r"\b(threat(en(ed)?)?|intimidat\w*|kill me|dhamki)\b", ["Section 503 PPC", "Section 506 PPC", "Section 154 CrPC"]),
    (r"\b(fir|police (refus\w*|not (register|lodg)\w*)|thana|register (a )?case|file (a )?case|complaint against)\b",
     ["Section 154 CrPC", "Section 22A CrPC", "Section 200 CrPC"]),
    (r"\b(stole|stolen|theft|thief|rob(bed|bery)?|snatch(ed)?|chori)\b",
     ["Section 378 PPC", "Section 379 PPC", "Section 392 PPC", "Section 154 CrPC"]),
    (r"\b(cheat(ed|ing)?|fraud|scam(med)?|took my money|not (giving|returning|paying) (back )?(my )?money|"
     r"money (back|not returned)|deceiv\w*|dhoka)\b",
     ["Section 415 PPC", "Section 420 PPC", "Section 405 PPC", "Section 406 PPC", "Section 154 CrPC"]),
    (r"\b(cheque|check) (bounced?|dishonou?red|returned)\b|\bbounced? (cheque|check)\b",
     ["Section 489F PPC", "Section 154 CrPC"]),
    (r"\b(not pa(y|id)|unpaid|salary|wages?|dues)\b",
     ["Section 15 Payment of Wages Act", "Section 12 West Pakistan Shops and Establishments Ordinance",
      "Section 33 Industrial Relations Act 2012"]),
    (r"\b(fired|sacked|terminated|dismissed|lost my job|removed from (my )?job|laid off)\b",
     ["Section 33 Industrial Relations Act 2012"]),
    (r"\b(khula|divorce|talaq|dissolution|husband (beats|refuses|left)|leave my husband)\b",
     ["Section 2 Dissolution of Muslim Marriages Act", "Section 7 Muslim Family Laws Ordinance"]),
    (r"\b(harass(ed|ment)?|eve[- ]teas\w*|stalk\w*)\b", ["Section 509 PPC", "Section 354 PPC"]),
    (r"\b(land|plot|house|property) (was |has been )?(taken|occupied|grabbed|captured)|\bqabza\b|illegal(ly)? (occupied|dispossess\w*)",
     ["Section 3 Illegal Dispossession Act"]),
    (r"\b(arrest(ed)?|custody|detain(ed)?|bail)\b",
     ["Section 497 CrPC", "Section 496 CrPC", "Article 10 Constitution"]),
    (r"\bfair trial\b", ["Article 10A Constitution"]),
]
_TOPICS = [(re.compile(p, re.I), provs) for p, provs in TOPICS]


def topic_provisions(text):
    """Core provisions for the citizen problems mentioned in the text (in order, no duplicates)."""
    out = []
    for pat, provs in _TOPICS:
        if pat.search(text):
            out.extend(p for p in provs if p not in out)
    return out


def clean_formal(formal):
    """The base model's formal search query, minus any section/Article numbers or Act names it made up."""
    f = re.sub(r"\b(sections?|ss?\.|articles?|art\.)\s*\d+[\w\-]*(\(\w+\))*", " ", formal, flags=re.I)
    f = re.sub(r"\b(of )?(the )?[A-Z][\w\-]*( [A-Z][\w\-]*)* (Act|Ordinance|Code)(,? \d{4})?\b", " ", f)
    return " ".join(f.split())


def expand(question):
    """question + the legal terms it implies (deduplicated)."""
    add = []
    for pat, terms in _VOCAB:
        if pat.search(question):
            add.extend(t for t in terms.split() if t.lower() not in question.lower() and t not in add)
    return f"{question} ({' '.join(add)})" if add else question
