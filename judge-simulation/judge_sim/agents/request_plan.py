"""Facts-only proceeding identification shared by the website and validation runner."""
import json
import re

SYSTEM = (
    "Identify the requests pending before the present court. Return one entry for each distinct "
    "party seeking relief or appeal, including cross-appeals and connected proceedings when described. "
    "In scope, copy the party name or proceeding number from the facts, or use the specific role and "
    "proceeding type if unnamed. In current_request, state what that party asks this court to do. "
    "An earlier court decision is procedural history. Do not decide any request or invent identities. "
    "Group parties only when the facts describe one shared request. If the request is unclear, say so."
)
_LIMIT = 6
SCHEMA = {"type":"object","additionalProperties":False,"required":["requests"],"properties":{
    "requests":{"type":"array","minItems":1,"maxItems":_LIMIT,"items":{
        "type":"object","additionalProperties":False,"required":["scope","current_request"],
        "properties":{"scope":{"type":"string","minLength":1,"maxLength":160},
                      "current_request":{"type":"string","minLength":1,"maxLength":240}}}}}}

def identify(complete, facts):
    raw = complete(SYSTEM, "CASE FACTS:\n" + facts, SCHEMA, 650)
    requests = json.loads(raw)["requests"]
    if not isinstance(requests,list) or not 1 <= len(requests) <= _LIMIT:
        raise ValueError("Invalid number of current requests")
    result = []
    seen = set()
    for entry in requests:
        scope = entry["scope"].strip()
        request = entry["current_request"].strip()
        if not scope or not request or len(scope)>160 or len(request)>240:
            raise ValueError("Incomplete request identification")
        key = (scope.casefold(), request.casefold())
        if key not in seen:
            result.append({"scope":scope,"current_request":request})
            seen.add(key)
    return result

def focus(entry):
    return ("\n\nDecide only the following identified request. Check it against the facts. "
            "If unsupported, record insufficient evidence. Keep this scope verbatim.\n"
            + json.dumps(entry,ensure_ascii=False))


UNRESOLVED = "The supplied facts do not identify who seeks which relief in the current proceeding."


_MOTION = re.compile(
    r"\b(?:seeks?|seeking|sought|asks?|asked|challeng(?:e[ds]?|ing)|appeal(?:ed|ing|s)?|"
    r"petitioned|applied|requests?|requested|prays?|moved|file[sd]|filed a cross[- ]appeal)\b", re.I)
_HISTORY = re.compile(r"\b(?:dismissed|granted|allowed|decided|remitted|overturned|disposed of|issued orders)\b", re.I)
_OPPOSITION = re.compile(r"\b(?:against|opposed by|attacked|victim|witness|investments by|injured by)\s+(?:the )?$", re.I)
_INACTIVE = re.compile(
    r"^\s*(?:\(?(?:the )?(?:victim|witness|deceased)\)?|(?:(?:was|had been|was reportedly)\s+)?"
    r"(?:found dead|killed|murdered|died|injured|attacked)|opposes?|opposed|defended|contested the claim)\b", re.I)
_CURRENT = re.compile(r"\b(?:now|presently|currently|separately|cross[- ](?:appeal|petition)|in this court)\b", re.I)


def supported_request(scope, request, facts):
    """Check each proposed actor against the filing history before ruling."""
    actor = re.split(r"\s+(?:v(?:s)?\.?|versus|against|opposed by)\s+", scope, maxsplit=1, flags=re.I)[0]
    actor = re.sub(r"['’]s\s+.*$", "", actor).strip()
    actor = re.sub(r"\s*\[\d+\]$|\s+and (?:\d+ )?others$", "", actor, flags=re.I)
    actor = re.sub(r"^(?:Mst|Dr|Prof|Mr|Mrs)\.\s+", "", actor, flags=re.I)
    if not actor or not request.strip():
        return False
    name = re.compile(r"(?<!\w)" + re.escape(actor) + r"(?!\w)", re.I)
    acronym = re.search(name.pattern + r"(?:'s)?\s+\(([A-Z]{2,12})\)", facts)
    if acronym:
        name = re.compile(name.pattern + r"|\b" + acronym.group(1) + r"\b", re.I)
    sentences = re.split(r"(?<=[!?])\s+|(?<!Mst\.)(?<!Dr\.)(?<!Mr\.)(?<!No\.)(?<=\.)\s+(?=[A-Z])|\n+", facts)
    completed_writ = (re.search(r"\brespondents? (?:were|had)\b", facts, re.I)
                      and re.search(r"\bthey filed\b", facts, re.I)
                      and re.search(r"court issued|orders directing", facts, re.I))
    excluded = False
    seen = False
    topics = re.compile(r"\b(?:bail|eviction|injunction|maintenance|custody|reinstatement|pension)\b", re.I)
    requested = set(topics.findall(request.casefold()))
    for i, sentence in enumerate(sentences):
        match = name.search(sentence)
        if not match:
            continue
        seen = True
        prefix, tail = sentence[:match.start()], sentence[match.end():]
        action = _MOTION.search(tail)
        bridge = tail[:action.start()] if action else tail
        if _OPPOSITION.search(prefix) or _INACTIVE.match(tail):
            excluded = True
            continue
        if not action:
            continue
        if re.search(r"\b(?:against|whereas|but|while|by|opposed|defended)\b", bridge, re.I):
            continue
        if completed_writ and not _CURRENT.search(bridge) and action.group().lower() in {'challenging', 'seeking'}:
            excluded = True
            continue
        earlier = ' '.join(sentences[:i])
        later = ' '.join(sentences[i+1:])
        if re.search(r"\b(?:earlier|previously|originally|formerly)\b", prefix + bridge, re.I) and not _CURRENT.search(bridge):
            excluded = True
            continue
        if re.fullmatch('filed|applied',action.group(),re.I) and not _CURRENT.search(bridge):
            completed = _HISTORY.search(later) and re.search(r"\b(?:appeal|remitted|overturned|now challenges?)\b",later,re.I)
            prior = re.search(r"\b(?:appealed against|challenges?|challenged)\b", earlier,re.I)
            if (completed or prior) and not re.search(r"\b(?:petitioner|appellant)\b",actor + ' ' + bridge,re.I):
                excluded = True
                continue
        # Compare the requested relief with this actor's clause, excluding a cross-filing.
        clause = re.split(r"\b(?:while|whereas|but)\b|;", tail[action.start():], maxsplit=1, flags=re.I)[0]
        stated = set(topics.findall(clause.casefold()))
        if requested and stated and requested.isdisjoint(stated):
            excluded = True
            continue
        return True
    if excluded or re.search(r"\brespondents?\b",actor,re.I):
        return False
    if not seen and not re.search(r"\b(?:appeals?|petitions?|appellants?|petitioners?|applicants?|claimants?|plaintiffs?|tenants?|landlords?|revision)\b",actor,re.I):
        return False
    return True


def verified_identify(complete, facts):
    return [entry for entry in identify(complete, facts)
            if supported_request(entry['scope'], entry['current_request'], facts)]
