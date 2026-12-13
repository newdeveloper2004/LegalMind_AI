"""Build train-only JudgeSim supervision with separate order-reading and simulation tasks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from tokenizers import Tokenizer
from zipfile import ZipFile

import freeze
from source_grounded import CORPUS, HEADER, load_builder
from validation_ablation import BOUNDARY, START
from score import read_rows

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
SPLIT = freeze.SPLIT
OLD = SPLIT / "facts_statutes"
DEFAULT = SPLIT / "structured_v2"
LABELS = {
    "allowed": "Allowed", "accepted": "Allowed", "dismissed": "Dismissed",
    "rejected": "Dismissed", "disposed of": "Disposed with directions",
    "partly allowed": "Partly allowed", "partially allowed": "Partly allowed",
    "allowed in part": "Partly allowed", "acquitted": "Acquitted",
}
REQUEST = (
    r"(?:(?:instant|present|captioned|connected|main|these|both|all|consolidated|above|these)\s+)*"
    r"(?:(?:(?:regular|first|second|civil|criminal|writ|constitutional|constitutional writ|"
    r"bail|jail|review|tax|revision|leave)\s+){0,4})"
    r"(?:appeals?|petitions?|revisions?|references?|miscellaneous(?:\s+applications?)?|applications?|suits?)"
    r"(?:\s+(?:nos?\.?\s*)?[\d]+(?:[./-][\w-]+)*(?:\s+of\s+\d{4})?)?"
)
VERB = r"(?:partly allowed|partially allowed|allowed in part|allowed|accepted|dismissed|rejected|disposed of)"
PASSIVE = re.compile(
    rf"\b(?P<scope>{REQUEST})\s+(?:(?:is|are|stands?|shall stand|be)\s+|"
    rf"(?=hereby\s+))(?:(?:hereby|accordingly|therefore|consequently|thus)\s+)*(?P<verb>{VERB})\b", re.I,
)
ACTIVE = re.compile(rf"\b(?:we|i)\s+(?:(?:hereby|therefore|accordingly)\s+)?"
                    rf"(?P<verb>allow|accept|dismiss|reject|dispose of)\s+(?:(?:the|this|these)\s+)?"
                    rf"(?P<scope>{REQUEST})\b", re.I)
CLOSING = re.compile(
    r"\b(?:in view of (?:the )?(?:above|foregoing|aforementioned|aforesaid|what has been discussed)|"
    r"for (?:what has been discussed|the (?:above|foregoing|aforementioned) reasons)|"
    r"for the reasons (?:recorded|discussed|given|stated)(?: herein)? above|"
    r"in the light of (?:the )?(?:above|foregoing|aforesaid)|"
    r"as a result|consequently|resultantly|accordingly|upshot of (?:the )?(?:above|foregoing))\b", re.I,
)
SIGNATURE = re.compile(
    r"(?m)(?:^|\n)[ \t]*(?:\([A-Z][A-Z .\u2019'-]{5,65}\)\s*(?:\n|JUDGE)|"
    r"\(\s*(?:JUDGE|CHIEF JUSTICE)\s*\)|(?:JUDGE|CHIEF JUSTICE)\s*(?:\n|$)|"
    r"approved for reporting\b|announced in (?:the )?open court\b|signed on\b)", re.I,
)
NOT_OWN = re.compile(
    r"\b(?:quoted (?:above|below|as under)|reproduced (?:above|below|as under)|judgment reserved|"
    r"(?:the |learned )?(?:trial|lower|appellate) court (?:has|had|was)|"
    r"previously|if (?:the |this )?(?:appeal|petition|suit) (?:is|were)|"
    r"the learned counsel (?:prayed|submits?|argues?|contends?)|"
    r"(?:this|the) (?:petition|appeal) (?:was|had been))\b", re.I,
)
PRE_DECISION_END = re.compile(
    r"\b(?:arguments? heard|heard\.\s+record|(?:we|i) (?:have )?heard|heard (?:the |learned )?counsel|"
    r"record perused|(?:we|i) (?:have )?(?:carefully )?considered|my findings|our findings|"
    r"(?:we|i) (?:find|hold|conclude|are of the view)|for (?:the foregoing|what has been discussed)|"
    r"it is (?:held|concluded)|(?:our|my) considered (?:view|opinion))\b", re.I,
)
BAIL = re.compile(
    r"\b(?:admit(?:ted)?|enlarge[ds]?|release[ds]?)\s+(?:(?:the\s+)?(?:petitioner|appellant|accused|applicant)\s+)?"
    r"(?:on|to)\s+(?:(?:pre|post)[ -]arrest\s+)?bail\b|"
    r"\b(?:confirm(?:ed)?|grant(?:ed)?|refuse[ds]?|cancel(?:led)?|recall(?:ed)?)\s+"
    r"(?:(?:the\s+)?(?:interim\s+|pre[ -]arrest\s+|post[ -]arrest\s+)*)bail\b|"
    r"\bbail\s+(?:is\s+)?(?:hereby\s+)?(?:granted|refused|dismissed|confirmed|cancelled|recalled)\b", re.I,
)
CUSTODY = re.compile(r"\b(?:remand(?:ed)? (?:him|her|the accused) to|remand(?:ed)? to)"
                     r"\s+(?:judicial|police|physical)\s+(?:custody|remand)\b", re.I)
REMAND = re.compile(
    r"\b(?:remand(?:ed|s)?|remit(?:ted|s)?|send(?:s|ing)? back|sent back|returned)\s+"
    r"(?:(?:the|this|these)\s+(?:case|matter|appeals?|applications?|petitions?|suits?)\s+)?(?:back\s+)?to\s+"
    r"(?P<forum>(?:(?:the|learned|said|concerned|competent|appropriate|then)\s+)*"
    r"(?:(?:[\w.-]+\s+){0,8}?(?:Court|Tribunal|Judge|Magistrate|Authority|Committee|Agency|"
    r"Commission|Controller|Commissioners?|Board of Revenue|NEPRA|N\.I\.R\.C\.)"
    r"(?:\s*[,–-]\s*(?!who\b|which\b|with\b)(?:[A-Z][\w.-]+(?:\s+[A-Z][\w.-]+){0,3}))?"
    r"|respondent\s+(?:no\.?\s*)?\d+))\b", re.I,
)
REMAND_WORD = re.compile(r"\b(?:remand(?:ed|s)?|remit(?:ted|s)?|sent back|returned)\s+(?:back\s+)?(?:to\b|"
                         r"(?:the|this)\s+(?:matter|case|appeal|suit)\b)|"
                         r"\b(?:decid\w*|heard|heard and decided|determin\w*)\s+(?:the (?:matter|case)\s+)?afresh\b", re.I)
DEADLINE = re.compile(
    r"\b(?:(?:preferably|ordinarily)\s+)?within\s+(?:a period of\s+)?"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty[- ]five|"
    r"sixty|ninety|one hundred(?: and twenty)?)\s*(?:\(\d+\)\s*)?(?:working\s+)?(?:days?|weeks?|months?|years?)"
    r"(?:\s+(?:from|of|after)\s+(?:the\s+)?(?:date of\s+)?(?:the\s+)?"
    r"(?:receipt(?:\s+of\s+(?:the\s+|this\s+|a\s+|certified copy of\s+){0,4}"
    r"(?:the\s+|this\s+)?(?:order|judgment|decision))?|first appearance(?: of the parties)?|"
    r"passing of (?:this|the) order|announcement of (?:this|the) (?:order|judgment)|today|presentation))?"
    r"|\bon\s+\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", re.I,
)
MANDATE = re.compile(r"\b(?:shall|must|directed|directs?|may decide|to be decid\w*|expeditiously)\b", re.I)
MODIFY = re.compile(
    r"\b(?:is|are|shall be|stands?)\s+(?:hereby\s+)?"
    r"(?:modified|reduced|enhanced|commuted|altered|substituted|converted|varied|amended)\b|"
    r"\b(?:while maintaining|with (?:the )?above modification)\b|"
    r"\b(?:set aside|recall(?:ed)?|substitut(?:e|ed))\b.{0,60}\b(?:to the extent|only|in part)\b", re.I,
)
PRESERVE = re.compile(r"\b(?:maintain(?:ed|s|ing)?|retain(?:ed|s|ing)?|preserve(?:d|s)?|remains? intact|kept intact|"
                      r"remaining (?:directions|part|portion)|remainder|shall remain (?:in force|intact|unchanged))\b", re.I)
OTHER = re.compile(r"\b(?:set[ -]aside|quash(?:ed)?|acquitted|convicted|"
                   r"the (?:petition|appeal|suit) (?:is|stands) (?:withdrawn|infructuous)|leave (?:to appeal )?(?:declined|refused))\b", re.I)
EVIDENCE_VERB = re.compile(r"\b(?:under|in terms of|according to|in accordance with|in view of|"
                          r"by virtue of|read with|requires?|provides?|stipulates?|satisf(?:y|ies|ied)|"
                          r"empower\w*|entitle\w*|mandat\w*|prohibits?|permits?)\b", re.I)
NUMBER = re.compile(r"(?<!\w)\d+(?:(?:[,./-])\d+)*(?!\w)")
EXTRACT_SYSTEM = (
    "Extract the result from the present court's supplied operative passage. "
    "Copy every reported scope, forum, deadline and operative clause verbatim. Keep separate proceedings separate. "
    "A formal allowance or dismissal can coexist with a remand or a modification. "
    "A remand into custody is not a remand to another court. Return JSON with formal_orders and operative_actions. "
    "Use an empty array for unsupported information."
)
SIM_SYSTEM = (
    "Simulate the decision on the current Pakistani court request from the supplied pre-decision facts and "
    "statute excerpts. Do not treat an earlier decision or a party's submission as the present court's order. "
    "Return JSON with applicable_law and dispositions. Use only supported numbered excerpts. "
    "For each disposition state scope, verdict, remedy, remand_to, deadline, conditions, and order_changes. "
    "Put only terms supported in the inputs in remand_to, deadline and conditions. "
    "An order change has order, change and preserved fields. Use Insufficient evidence where the supplied material cannot resolve the request."
)


def shrink(text):
    return " ".join(text.split())


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def folded_span(text, query, start=0):
    """Find an exact source substring, allowing layout whitespace and smart apostrophes in an anchor."""
    terms = re.split(r"\s+", query.strip())
    if not terms or not terms[0]:
        return None
    # Use alternate apostrophes only for locating the anchor. Export the literal source span.
    pattern = r"\s+".join("".join("['’]" if c in "'’" else re.escape(c) for c in term) for term in terms)
    return next(iter(re.compile(pattern, re.I).finditer(text, start)), None)


def literal_sentences(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        end = match.start()
        sentence = text[start:end].strip()
        # A line wrap after abbreviations such as No. or Mr. does not end a clause.
        if re.search(r"\b(?:no|nos|mr|mrs|ms|dr|m/s|u/s|rs|st|sr|smt|mst|art|sec|cr|p)\.$", sentence, re.I):
            continue
        if sentence:
            yield sentence
        start = match.end()
    if (sentence := text[start:].strip()):
        yield sentence


def has_own_action(text):
    return bool(PASSIVE.search(text) or ACTIVE.search(text) or BAIL.search(text)
                or REMAND_WORD.search(text) or MODIFY.search(text) or OTHER.search(text))


def order_span(text, anchor=None, recovered=None):
    """Locate the shortest credible contiguous tail that covers this court's operative action."""
    region_start = max(len(text) - 3600, 0)
    if anchor:
        hit = folded_span(text, anchor, max(len(text) - 4800, 0))
        if hit is None:
            return None
        anchor_start = hit.start()
    elif recovered and recovered in text[-4200:]:
        anchor_start = text.rfind(recovered)
        if not has_own_action(recovered):
            return None
    else:
        candidates = []
        for cue in CLOSING.finditer(text, region_start):
            after = text[cue.start():]
            if len(after) > 1800 or not has_own_action(after[:520]):
                continue
            early = next(literal_sentences(after), "")
            if early and not NOT_OWN.search(early) and has_own_action(early):
                candidates.append(cue.start())
        if not candidates:
            return None
        # Multiple closely grouped dispositive sentences are part of the same order.
        anchor_start = candidates[-1]
        near = [offset for offset in candidates if anchor_start - offset < 360]
        anchor_start = near[0]
    inspect_start = max(0, anchor_start - 410)
    recent = list(CLOSING.finditer(text, inspect_start, anchor_start))
    if recent and anchor_start - recent[-1].start() <= 300:
        previous = text[recent[-1].start():anchor_start]
        if not NOT_OWN.search(previous) and (not has_own_action(previous) or len(previous) < 170):
            anchor_start = recent[-1].start()
    # Start with the sentence containing the anchor if it falls in the middle of a direction.
    candidate_start = anchor_start
    before = text[max(anchor_start - 190, 0):anchor_start]
    boundaries = list(BOUNDARY.finditer(before))
    if anchor and not CLOSING.match(text, anchor_start):
        start = max(anchor_start - len(before) + (boundaries[-1].end() if boundaries else 0),
                    text.rfind("\n", max(0, anchor_start - 190), anchor_start) + 1)
        if start >= anchor_start - 170 and start < anchor_start:
            candidate_start = start
    match_end = min(len(text), anchor_start + 2250)
    footer = SIGNATURE.search(text, anchor_start, match_end)
    end = footer.start() if footer else match_end
    order = text[candidate_start:end].strip()
    if not order or not has_own_action(order) or len(order) > 2000 or len(order.split()) < 9:
        return None
    start = text.index(order, candidate_start, end)
    return start, start + len(order)


def formal_label(verb):
    value = shrink(verb).casefold()
    values = {"allow": "allowed", "accept": "accepted", "dismiss": "dismissed",
              "reject": "rejected", "dispose of": "disposed of"}
    return LABELS[values.get(value, value)]


def extract_target(order, reviewed=None):
    formals, actions = [], []
    for sentence in literal_sentences(order):
        if NOT_OWN.search(sentence) and not CLOSING.search(sentence[:90]):
            continue
        for hit in sorted([*PASSIVE.finditer(sentence), *ACTIVE.finditer(sentence)], key=lambda m: m.start()):
            formals.append({"scope": hit["scope"], "verdict": formal_label(hit["verb"]), "quote": hit[0]})
        if (m := REMAND.search(sentence)) and not CUSTODY.search(sentence):
            actions.append({"type": "remand", "quote": sentence, "recipient": m["forum"]})
        elif REMAND_WORD.search(sentence) and not CUSTODY.search(sentence):
            actions.append({"type": "remand", "quote": sentence})
        if BAIL.search(sentence):
            actions.append({"type": "bail", "quote": sentence})
        if CUSTODY.search(sentence):
            actions.append({"type": "custody", "quote": sentence})
        if MODIFY.search(sentence):
            actions.append({"type": "modify", "quote": sentence})
        if PRESERVE.search(sentence) and MODIFY.search(order):
            actions.append({"type": "preserve", "quote": sentence})
        if OTHER.search(sentence):
            actions.append({"type": "other_operative_action", "quote": sentence})
        if MANDATE.search(sentence) or REMAND_WORD.search(sentence):
            for hit in DEADLINE.finditer(sentence):
                deadline = hit[0]
                if not deadline.lower().startswith("on ") or "appear" in sentence.casefold():
                    actions.append({"type": "deadline", "quote": sentence, "deadline": deadline})
    if reviewed:
        for evidence in reviewed["order_evidence"]:
            hit = folded_span(order, evidence)
            if hit is None:
                continue
            for locate in DEADLINE.finditer(hit[0]):
                value = locate[0]
                if not any(a.get("deadline") == value or value in a.get("deadline", "") for a in actions):
                    actions.append({"type": "deadline", "quote": hit[0], "deadline": value})
    return {"formal_orders": formals, "operative_actions": actions}


def facts_excerpt(source, order_at):
    # Keep a short contiguous opening before reasoning, never a generated case summary.
    end = min(order_at - 80, len(source) * 3 // 5, 5200)
    if end < 440:
        return []
    start_cue = START.search(source, 0, min(end, 2100))
    if start_cue is None:
        return []
    start = start_cue.start()
    reasoning = PRE_DECISION_END.search(source, start, end)
    if reasoning:
        end = reasoning.start()
    if end - start < 200:
        return []
    facts = []
    for sentence in literal_sentences(source[start:end]):
        if not sentence.rstrip('”"').endswith((".", "?", "!")):
            continue
        if CLOSING.search(sentence) and has_own_action(sentence):
            break
        if re.search(r"\b(?:hereby|we direct|the instant (?:petition|appeal) is "
                     r"(?:allowed|dismissed)|we (?:hereby )?(?:allow|dismiss|remand))\b", sentence, re.I):
            break
        if sum(len(s.split()) for s in facts) + len(sentence.split()) > 235:
            break
        facts.append(sentence)
    return facts if sum(len(s.split()) for s in facts) >= 52 else []


def near_signature(text):
    words = normalized(text).split()
    if len(words) > 1700:
        words = words[:1000] + words[-700:]
    return {tuple(words[i:i + 6]) for i in range(len(words) - 5)}


def duplicate_checker(held_docs, held_fact_keys, builder):
    urls = {builder.document_key(doc) for doc in held_docs.values() if doc["source_url"]}
    texts = {sha256(normalized(doc["full_text"]).encode()).digest() for doc in held_docs.values()}
    samples = {jid: near_signature(doc["full_text"]) for jid, doc in held_docs.items()}
    inverted = defaultdict(set)
    # Sparse shared shingles shortlist close documents. Boilerplate shingles cannot dominate.
    for jid, signature in samples.items():
        for shingle in sorted(signature)[::11]:
            inverted[shingle].add(jid)
    def check(doc, old_facts):
        if builder.document_key(doc) in urls or sha256(normalized(doc["full_text"]).encode()).digest() in texts:
            return "held_out_duplicate_source"
        if normalized(old_facts) in held_fact_keys:
            return "held_out_duplicate_facts"
        signature = near_signature(doc["full_text"])
        hits = Counter(jid for shingle in signature for jid in inverted.get(shingle, ()) if len(inverted[shingle]) <= 10)
        for jid, _ in hits.most_common(6):
            other = samples[jid]
            common = len(signature & other)
            if common >= 85 and common / len(signature | other) >= 0.75:
                return "held_out_near_duplicate_source"
        return ""
    return check


def conversation(system, user, target):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}]}

def law_evidence(builder, lookup, doc, order_at, facts, *, extended=False):
    """Find provisions visibly used in the court's reasons rather than copying old labels."""
    text = doc["full_text"]
    area = doc["legal_area"]
    extracts = {}
    source_used = {}
    cited_in_arguments = {}
    year = int(doc["year"] or 0)

    def clause_matches(passage):
        return lookup.find(builder.law_aliases(passage), area)

    # Source order and the reasoning directly preceding it are local annotation evidence.
    lookback = 8600 if extended else 4900
    tail = text[max(order_at - lookback, 0):min(len(text), order_at + 1550)]
    last_named_act = set()
    for sentence in literal_sentences(tail):
        nearby = last_named_act
        if extended:
            last_named_act = lookup.mentioned_acts(builder.law_aliases(sentence))
        if (len(sentence) > 1000 or not EVIDENCE_VERB.search(sentence)
                or re.search(r"\b(?:counsel\s+(?:prays?|argues?|submitted|contends?|submits?)|"
                             r"as argued by|relied upon by learned counsel)\b",
                             sentence, re.I)):
            continue
        matches = clause_matches(sentence)
        if extended and not matches and len(nearby) == 1 and re.search(
            r"\b(?:the|said) (?:Act|Ordinance|Code)|(?:Act|Ordinance|Code) ibid\b", sentence, re.I,
        ):
            # Resolve the shorthand only if the adjacent sentence identifies a single Act.
            shorthand = re.sub(r"\b(?:the|said) (?:Act|Ordinance|Code)(?: ibid)?\b",
                               next(iter(nearby)), sentence, flags=re.I)
            matches = clause_matches(shorthand)
        for hit in matches:
            source_used.setdefault(hit.section.section_id, (hit, sentence))

    for sentence in facts.splitlines():
        for hit in clause_matches(sentence):
            if hit.section.section_id not in source_used:
                cited_in_arguments.setdefault(hit.section.section_id, (hit, sentence))
    if not source_used:
        return []
    max_evidence_words = 480
    # Favor references visible in facts, then the court's last cited rule.
    facts_ids = {hit.section.section_id for hit in clause_matches(facts)}
    ranked = sorted(reversed(source_used), key=lambda sid: sid not in facts_ids)
    for sid, (hit, evidence) in [(sid, source_used[sid]) for sid in ranked] + list(cited_in_arguments.items()):
        if len(extracts) >= 4:
            break
        section = hit.section
        created = re.search(r"\b((?:18|19|20)\d{2})\s*$", section.act_name)
        if created and year and int(created[1]) > year:
            continue
        max_words = min(205, max_evidence_words)
        excerpt = builder.subsection_excerpt(section.text, facts, hit.subsections, max_words)
        if not excerpt:
            continue
        extracts[sid] = {
            "id": sid, "label": section.label, "excerpt": excerpt, "source_url": section.source_url,
            "status": "court_text_support" if sid in source_used else "input_mention_only",
            "evidence": evidence, "subsections": list(hit.subsections),
        }
        max_evidence_words -= len(excerpt.split())
    if not any(item["status"] == "court_text_support" for item in extracts.values()):
        return []
    # Determine positions without using outcome or amendment information.
    return sorted(extracts.values(),
                  key=lambda item: sha256(f"{doc['judgment_id']}|{item['id']}".encode()).digest())


def literal_in(text, quote):
    return bool(quote.strip() and quote in text)


def alnum_in(text, phrase):
    simple = normalized(phrase)
    return bool(simple and f" {simple} " in f" {normalized(text)} ")


def as_tasks(facts, order, target, law, manual, *, bail_request):
    """Emit conservative prediction targets or an explicit reason for keeping extraction only."""
    if not facts:
        return None, "no_clean_predecision_facts"
    if not law:
        return None, "no_supported_statute"
    if not target["formal_orders"] and not target["operative_actions"]:
        return None, "missing_court_action"
    formals = {(item["scope"].casefold(), item["verdict"]) for item in target["formal_orders"]}
    actions = target["operative_actions"]
    grouped = len(formals) > 1 or any(re.search(r"\b(?:both|all|connected|petitions|appeals|applications|"
                                                r"revisions|references|suits)\b", item["scope"], re.I)
                                    for item in target["formal_orders"])
    related = re.findall(r"\b(?:appeal|petition|revision|reference|application)\s+no(?:s)?\.?\s*[\d]+(?:[./-][\w-]+)*", order, re.I)
    parties = re.findall(r"\b(?:petitioner|appellant|applicant|accused)\s+no(?:s)?\.?\s*(\d+)", order, re.I)
    if grouped or len({normalized(item) for item in related}) > 1 or len(set(parties)) > 1:
        return None, "multiple_proceedings_need_scope_review"
    if re.search(r"\b(?:no\.?)?\s*\d+\s*(?:&|and)\s*\d+\s+(?:namely|are seeking)|"
                 r"\b(?:separate|connected|co-accused) (?:appeals?|applications?|petitions?)\b", facts, re.I):
        return None, "multiple_proceedings_need_scope_review"
    if re.search(r"\b(?:majority|dissenting|infructuous|not pressed|withdrawn|"
                 r"disposed of as|whereas|subject to modification)\b", order, re.I) and manual is None:
        return None, "conditional_or_multiple_actions_need_review"

    if bail_request:
        def arrest_stage(text):
            return {m.group(1).casefold() for m in re.finditer(r"\b(pre|post)[ -]arrest bail\b", text, re.I)}
        from_facts = arrest_stage(facts)
        from_order = arrest_stage(order)
        if from_facts and from_order and from_facts != from_order:
            return None, "arrest_stage_needs_review"

    applied = [i for i, ref in enumerate(law, 1) if ref["status"] == "court_text_support"]
    types = {action["type"] for action in actions}
    verdict = next(iter(formals))[1] if formals else ""
    action = ""
    changes = []
    scope = "Current request"
    if len(formals) == 1:
        scope_quote = target["formal_orders"][0]["scope"]
        if alnum_in(facts, scope_quote):
            scope = scope_quote

    if bail_request and ("bail" in types or verdict == "Dismissed" and "bail" in order.casefold()):
        relevant = " ".join(a["quote"] for a in actions if a["type"] == "bail")
        if re.search(r"\b(?:cancelled|canceled|recalled|cancel bail|recall bail)\b", relevant, re.I):
            verdict, action = "Bail cancelled", "Cancel the existing bail."
        elif re.search(r"\b(?:refused|refuse|declined|denied|dismissed)\b", relevant, re.I) or verdict == "Dismissed":
            verdict, action = "Bail refused", "Refuse the bail application."
        elif re.search(r"\b(?:admit(?:ted)?|enlarge[ds]?|release[ds]?|grant(?:ed)?|confirm(?:ed)?)\b", relevant, re.I):
            verdict, action = "Bail granted", "Grant the bail application."
    elif "remand" in types and "custody" not in types and "modify" not in types:
        if verdict not in {"", "Allowed", "Partly allowed", "Disposed with directions"}:
            return None, "remand_conflicts_with_formal_disposition"
        verdict = verdict or "Remanded"
        action = "Return the matter for a fresh decision."
        if re.search(r"\b(?:set[ -]aside|quash)\b", order, re.I):
            action = "Set aside the challenged decision and return the matter for a fresh decision."
    elif "modify" in types and manual and manual["disposition"]["order_changes"]:
        # Exact figures stay in the extraction task if the model could not know them beforehand.
        manual_decision = manual["disposition"]
        source_safe_changes = []
        for change in manual_decision["order_changes"]:
            texts = (change["order"], change["change"], change["preserved"])
            if any(found not in order or found not in facts for t in texts for found in NUMBER.findall(t)):
                continue
            source_safe_changes.append(change)
        if not source_safe_changes:
            return None, "operative_modification_figures_absent_from_facts"
        changes = source_safe_changes
        action = source_safe_changes[0]["change"]
        verdict = verdict or "Order modified"
    elif "modify" in types or "preserve" in types:
        return None, "structured_modification_needs_scope_review"
    elif re.search(r"\b(?:is|are|hereby)\s+(?:hereby\s+)?acquitted\b", order, re.I):
        verdict, action = "Acquitted", "Acquit the accused."
    elif verdict == "Dismissed" and not re.search(
        r"\b(?:directed|shall|must|set[ -]aside|refund|restore|amend|modify|decreed|infructuous|"
        r"(?:is|are) at liberty|without prejudice)\b", order, re.I,
    ):
        action = "Dismiss the current request."
    elif verdict == "Allowed" and re.search(r"\b(?:set[ -]aside|quash(?:ed)?)\b", order, re.I) and not re.search(
        r"\b(?:directed|shall|must|restore|reinstate|decreed|quantum|amount|partly|"
        r"upheld|permitted|entitled|application\b.{0,125}\b(?:allowed|accepted))\b", order, re.I,
    ):
        action = "Allow the current request and set aside the challenged decision."
    if not verdict or not action:
        return None, "operative_relief_needs_review"

    # A verbatim receiving body or deadline which appears only in the historical order is
    # extraction supervision. It must not become a fact-to-verdict training target.
    destinations = [a["recipient"] for a in actions if "recipient" in a and alnum_in(facts, a["recipient"])]
    deadlines = [a["deadline"] for a in actions if "deadline" in a and literal_in(facts, a["deadline"])]
    disposition = {
        "scope": scope, "verdict": verdict, "remedy": action,
        "remand_to": destinations[0] if len(set(destinations)) == 1 else "",
        "deadline": deadlines[0] if len(set(deadlines)) == 1 else "",
        "conditions": [], "order_changes": changes,
    }
    rendered = "\n\n".join(f"[{i}] {item['label']}\n{item['excerpt']}" for i, item in enumerate(law, 1))
    input_text = "CASE FACTS AND PROCEDURAL HISTORY:\n" + facts + HEADER + rendered + "\n\nDecide the current request."
    assert not literal_in(input_text, order)
    return conversation(SIM_SYSTEM, input_text, {"applicable_law": applied, "dispositions": [disposition]}), ""


def reviewed_simulation(jid, review, doc, facts, order, sections, builder):
    if not facts or not all(alnum_in(facts, marker) for marker in review["fact_markers"]):
        return None, None, "reviewed_scope_missing_from_predecision_facts"
    if not all(folded_span(order, marker) for marker in review["source_markers"]):
        return None, None, "reviewed_scope_missing_from_selected_order"
    law = []
    for sid, anchor, focus in review["law"]:
        if sid not in sections:
            return None, None, "reviewed_statute_missing_from_index"
        section = sections[sid]
        cited = folded_span(doc["full_text"], anchor)
        excerpt = builder.subsection_excerpt(section.text, facts, tuple(focus), 295)
        if not cited or not excerpt:
            return None, None, "reviewed_statute_excerpt_unavailable"
        law.append({"id": sid, "label": section.label, "excerpt": excerpt, "source_url": section.source_url,
                    "status": "court_text_support", "evidence": cited[0], "subsections": focus,
                    "review_status": "reviewed_scope"})
    decisions = []
    for item in review["dispositions"]:
        decision = {"remand_to": "", "deadline": "", "conditions": [], "order_changes": [], **item}
        if decision["remand_to"] and not alnum_in(facts, decision["remand_to"]):
            decision["remand_to"] = ""
        if any(number not in facts or number not in order for field in ("scope", "remedy", "remand_to", "deadline")
               for number in NUMBER.findall(decision[field])):
            return None, None, "reviewed_figures_missing_from_facts_or_order"
        decisions.append(decision)
    rendered = "\n\n".join(f"[{i}] {item['label']}\n{item['excerpt']}" for i, item in enumerate(law, 1))
    user = "CASE FACTS AND PROCEDURAL HISTORY:\n" + facts + HEADER + rendered + "\n\nDecide the current request."
    assert not literal_in(user, order), jid
    target = {"applicable_law": list(range(1, len(law) + 1)), "dispositions": decisions}
    return conversation(SIM_SYSTEM, user, target), law, ""


def merge_formal_orders(existing, discovered):
    combined = list(existing)
    for item in discovered:
        same = next((record for record in combined if record["verdict"] == item["verdict"]
                     and (normalized(record["quote"]) in normalized(item["quote"])
                          or normalized(item["quote"]) in normalized(record["quote"]))), None)
        if same is None:
            combined.append(item)
        elif len(item["quote"]) > len(same["quote"]):
            combined[combined.index(same)] = item
    return combined


def fit_tokens(tokenizer, example, limit):
    # Account for message headers and expected end markers.
    return sum(len(tokenizer.encode(msg["content"]).ids) + 12 for msg in example["messages"]) <= limit


def dedup_text_key(doc, builder):
    return builder.document_key(doc), sha256(normalized(doc["full_text"]).encode()).hexdigest()


def balanced(rows, verdict_for, by_id):
    others = sum(verdict_for[jid] != "Dismissed" for jid in rows)
    cap = max(1, others // 2)
    selected = {jid for jid in rows if verdict_for[jid] != "Dismissed"}
    groups = defaultdict(deque)
    for jid in sorted(rows, key=lambda i: sha256(i.encode()).hexdigest()):
        if verdict_for[jid] == "Dismissed":
            groups[by_id[jid]["legal_area"]].append(jid)
    while groups and len(selected) < others + cap:
        for area in list(groups):
            selected.add(groups[area].popleft())
            if not groups[area]:
                del groups[area]
            if len(selected) == others + cap:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expanded", action="store_true", help="Use the expanded order and scope review")
    args = parser.parse_args()
    if args.out is None:
        args.out = SPLIT / "structured_v3" if args.expanded else DEFAULT
    if args.expanded:
        from expand_structured_orders import extra_facts, fallback_order_span, formal_items, reviewed_actions, reviewed_order_span
    args.out.mkdir(parents=True, exist_ok=True)
    builder = load_builder()

    manifest_old = json.loads((OLD / "manifest.json").read_bytes())
    checked = {name: freeze.hash_file(SPLIT / name) for name in manifest_old["held_out_sha256"]}
    assert checked == manifest_old["held_out_sha256"]
    train = builder.split("train", 2901)
    val, test = builder.split("val", 273), builder.split("test", 284)
    held = val.keys() | test.keys()
    assert len(held) == 557 and held.isdisjoint(train)
    held_facts = {normalized(facts) for _, facts in [*val.values(), *test.values()]}
    wanted = set(train) | held
    with gzip.open(CORPUS, "rt", encoding="utf8") as handle:
        docs = {r["judgment_id"]: r for line in handle if (r := json.loads(line))["judgment_id"] in wanted}
    held_docs = {jid: docs[jid] for jid in held if jid in docs}
    assert held_docs.keys() == held
    duplicate = duplicate_checker(held_docs, held_facts, builder)

    prior = {r["judgment_id"]: r for r in read_rows(OLD / "train_meta.jsonl")}
    priority = json.loads((SCRIPTS / "judgesim_priority_review.json").read_bytes())
    reviews = {r["id"]: r for r in json.loads((HERE / "source_order_reviews.json").read_bytes())}
    hand_targets = {r["judgment_id"]: r for r in json.loads((HERE / "structured_training_remedies.json").read_bytes())["annotations"]}
    expanded_reviews = json.loads((HERE / "expanded_order_reviews.json").read_bytes()) if args.expanded else {}
    simulation_reviews = json.loads((HERE / "expanded_simulation_reviews.json").read_bytes()) if args.expanded else {}
    assert set(priority) | set(reviews) | set(hand_targets) | expanded_reviews.keys() | simulation_reviews.keys() <= train.keys()
    lookup, sections = builder.provisions()
    with ZipFile(freeze.ARCHIVE / "JudgeSim-Step957-Balanced-Train-Bundle.zip") as archive:
        tokenizer = Tokenizer.from_str(archive.read("checkpoint-957/tokenizer.json").decode("utf8"))

    reasons, stats, extraction_types = Counter(), Counter(), Counter()
    archive_rows, extraction_rows, extraction_ids, report = [], [], [], []
    examples, sim_verdicts, seen_sources, seen_texts = {}, {}, set(), set()
    for jid, (old_meta, old_facts) in train.items():
        doc = docs.get(jid)
        if doc is None:
            report.append({"judgment_id": jid, "reason": "missing_archived_judgment"})
            reasons["missing_archived_judgment"] += 1
            continue
        source = doc["full_text"]
        legacy_numbers = set(NUMBER.findall(old_facts))
        if legacy_numbers - set(NUMBER.findall(source)):
            stats["legacy_fact_rows_with_number_strings_missing_from_source"] += 1
        exclusion = duplicate(doc, old_facts)
        url_key, text_key = dedup_text_key(doc, builder)
        if not exclusion and (url_key in seen_sources or text_key in seen_texts):
            exclusion = "duplicate_within_training"
        if exclusion:
            report.append({"judgment_id": jid, "source_url": doc["source_url"], "reason": exclusion})
            reasons[exclusion] += 1
            continue
        # Reviews may differ in the summary, but their order anchors are checked against source.
        hand = hand_targets.get(jid)
        added = reviews.get(jid)
        prior_review = priority.get(jid)
        old_order = prior.get(jid, {}).get("operative_passage")
        anchor = (added["order"] if added else prior_review["order_anchor"] if prior_review else None)
        if prior_review:
            assert sha256(source.encode()).hexdigest() == prior_review["source_sha256"], jid
        if hand:
            assert all(folded_span(source, item, max(0, len(source) - 9000)) for item in hand["order_evidence"]), jid
        if hand:
            # Prefer the earliest verified anchor in an independently reviewed remand or modification.
            how = [folded_span(source, item, max(0, len(source) - 9000)) for item in hand["order_evidence"]]
            final = min(how, key=lambda hit: hit.start())
            if final.start() >= len(source) - 4800:
                anchor = final[0]
        extra_review = expanded_reviews.get(jid)
        span = reviewed_order_span(source, extra_review) if extra_review else None
        if span is None:
            span = order_span(source, anchor, old_order)
        recovered_boundary = False
        if args.expanded and span is None:
            span = fallback_order_span(source)
            recovered_boundary = span is not None
        if span is None:
            report.append({"judgment_id": jid, "source_url": doc["source_url"], "reason": "order_boundary_needs_review"})
            reasons["order_boundary_needs_review"] += 1
            continue
        start, stop = span
        order = source[start:stop]
        target = extract_target(order, hand)
        if args.expanded:
            if recovered_boundary or extra_review or not target["formal_orders"]:
                target["formal_orders"] = merge_formal_orders(target["formal_orders"], formal_items(order))
            if extra_review:
                try:
                    items = reviewed_actions(order, extra_review)
                except ValueError as exc:
                    report.append({"judgment_id": jid, "reason": "expanded_review_anchor_not_found",
                                   "source_url": doc["source_url"], "review_detail": str(exc)})
                    reasons["expanded_review_anchor_not_found"] += 1
                    continue
                for reviewed_item in items:
                    target["operative_actions"] = [item for item in target["operative_actions"]
                        if not (item["type"] == reviewed_item["type"] and
                                (normalized(reviewed_item["quote"]) in normalized(item["quote"]) or
                                 normalized(item["quote"]) in normalized(reviewed_item["quote"])))]
                    target["operative_actions"].append(reviewed_item)
                stats["individually_reviewed_expansion_cases"] += 1
            if recovered_boundary:
                stats["additional_order_boundaries_recovered"] += 1
        if not target["formal_orders"] and not target["operative_actions"]:
            report.append({"judgment_id": jid, "source_url": doc["source_url"], "reason": "order_action_needs_review"})
            reasons["order_action_needs_review"] += 1
            continue
        for item in [*target["formal_orders"], *target["operative_actions"]]:
            assert literal_in(order, item["quote"]), (jid, item)
            for key in ("deadline", "recipient", "scope"):
                if key in item:
                    assert literal_in(item["quote"], item[key]), (jid, item)
            if item.get("scope_evidence"):
                assert literal_in(order, item["scope_evidence"]), (jid, item)
        seen_sources.add(url_key)
        seen_texts.add(text_key)
        fact_parts = facts_excerpt(source, start)
        if args.expanded and not fact_parts:
            fact_parts = extra_facts(source, start)
            stats["additional_predecision_excerpts_recovered"] += bool(fact_parts)
        if ranges := simulation_reviews.get(jid, {}).get("fact_ranges"):
            reviewed_parts = []
            for first, last in ranges:
                a = folded_span(source, first)
                b = folded_span(source, last, a.end()) if a else None
                assert a and b and b.end() < start and b.end() - a.start() <= 2850, jid
                reviewed_parts.append(source[a.start():b.end()])
            fact_parts = reviewed_parts
        facts = "\n".join(fact_parts)
        offsets = []
        cursor = 0
        for part in fact_parts:
            loc = source.find(part, cursor, start)
            assert loc >= 0, jid
            offsets.append([loc, loc + len(part)])
            cursor = loc + len(part)
        law = law_evidence(builder, lookup, doc, start, facts, extended=args.expanded) if facts else []
        if args.expanded and prior_review and facts:
            ids = {entry["id"] for entry in law}
            for provision in prior_review["statutes"]:
                sid = provision["id"]
                evidence = provision.get("judgment_reference") or ""
                if sid in ids or sid not in sections or not re.match(r"(?:sections?|articles?|rules?)\s+\d", evidence, re.I):
                    continue
                hit = folded_span(source, evidence, max(start - 10500, 0))
                if hit is None:
                    continue
                # Only carry the reviewed subsection when it can be rendered from the
                # currently indexed law as intact statutory text.
                section = sections[sid]
                excerpt = builder.subsection_excerpt(section.text, facts, tuple(provision.get("subsections", [])), 205)
                if not excerpt:
                    continue
                law = [{"id": sid, "label": section.label, "excerpt": excerpt, "source_url": section.source_url,
                        "status": "court_text_support", "evidence": hit[0],
                        "subsections": provision.get("subsections", []),
                        "review_status": "reviewed_expansion"}] + law[:3]
                stats["reviewed_law_evidence_corrections"] += 1
                break
        row = {
            "judgment_id": jid, "source_url": doc["source_url"], "source_sha256": sha256(source.encode()).hexdigest(),
            "legal_area": doc["legal_area"], "split": "train", "legacy_verdict": old_meta["verdict"],
            "court_order": order, "order_offsets": [start, stop], "facts": facts, "facts_excerpt_offsets": offsets,
            "order_target": target, "law_evidence": law,
            "provenance": ("expanded_review_anchor" if extra_review else
                           "expanded_literal_order_screen" if recovered_boundary else
                           "previous_review_anchor" if anchor else "literal_order_screen"),
        }
        verdicts_found = {item["verdict"] for item in target["formal_orders"]}
        if verdicts_found and builder.LABELS.get(old_meta["verdict"]) not in verdicts_found:
            row["legacy_headline_differs"] = True
            stats["legacy_headline_differs_from_formal_order"] += 1
        archive_rows.append(row)

        extraction = conversation(EXTRACT_SYSTEM, "OPERATIVE ORDER:\n" + order, target)
        if fit_tokens(tokenizer, extraction, 3072):
            extraction_ids.append({"judgment_id": jid, "split": "train", "source_sha256": row["source_sha256"]})
            extraction_rows.append(extraction)
            extraction_types.update({item["type"] for item in target["operative_actions"]})
            stats["extraction_with_formal_order"] += bool(target["formal_orders"])
            stats["extraction_with_multiple_formal_orders"] += len(target["formal_orders"]) > 1
            stats["extraction_with_remand_recipient"] += any("recipient" in item for item in target["operative_actions"])
        else:
            report.append({"judgment_id": jid, "source_url": doc["source_url"], "reason": "extraction_context_too_long"})
            reasons["extraction_context_too_long"] += 1

        from judgesim_order_recovery import BAIL_REQUEST
        if jid in simulation_reviews:
            simulation, reviewed_law, why = reviewed_simulation(
                jid, simulation_reviews[jid], doc, facts, order, sections, builder)
            if simulation is not None:
                row["law_evidence"] = reviewed_law
                row["prediction_review"] = "source_checked_scope"
                stats["individual_simulation_scope_reviews_used"] += 1
        else:
            simulation, why = as_tasks(facts, order, target, law, hand, bail_request=bool(BAIL_REQUEST.search(facts)))
        if simulation is not None and not fit_tokens(tokenizer, simulation, 3072):
            simulation, why = None, "simulation_context_too_long"
        if simulation is None:
            report.append({"judgment_id": jid, "source_url": doc["source_url"], "reason": why})
            reasons[why] += 1
        else:
            examples[jid] = simulation
            verdict_set = {d["verdict"] for d in json.loads(simulation["messages"][-1]["content"])["dispositions"]}
            sim_verdicts[jid] = next(iter(verdict_set)) if len(verdict_set) == 1 else "Mixed outcomes"

    rows_by_id = {r["judgment_id"]: r for r in archive_rows}
    selected = balanced(examples, sim_verdicts, rows_by_id)
    assert selected <= set(rows_by_id) <= set(train) and set(rows_by_id).isdisjoint(held)
    assert len(rows_by_id) == len(archive_rows)
    assert len(extraction_rows) == len(extraction_ids)
    kept = sorted(selected, key=lambda jid: sha256(f"structured-v2|{jid}".encode()).hexdigest())
    assert {r["judgment_id"] for r in report} | set(kept) | set(examples) == train.keys()
    for jid in sorted(examples.keys() - selected):
        report.append({"judgment_id": jid, "source_url": docs[jid]["source_url"], "reason": "dismissal_cap"})
        reasons["dismissal_cap"] += 1
    files = {
        "case_records.jsonl": archive_rows,
        "simulation_train.jsonl": [examples[jid] for jid in kept],
        "simulation_meta.jsonl": [{"judgment_id": jid, "split": "train", "verdict": sim_verdicts[jid],
                                  "source_sha256": rows_by_id[jid]["source_sha256"]} for jid in kept],
        "order_extraction_train.jsonl": extraction_rows,
        "order_extraction_meta.jsonl": extraction_ids,
        "review_queue.jsonl": report,
    }
    if args.expanded:
        by_reason = defaultdict(list)
        for item in report:
            by_reason[item["judgment_id"]].append(item["reason"])
        extractable = {item["judgment_id"] for item in extraction_ids}
        files["training_catalog.jsonl"] = [
            {"judgment_id": jid, "split": "train", "original_verdict": original[0]["verdict"],
             "order_extraction": jid in extractable, "simulation": jid in selected,
             "source_url": docs[jid]["source_url"] if jid in docs and not
             any(reason.startswith("held_out_") for reason in by_reason[jid]) else "",
             "review_reasons": by_reason[jid]}
            for jid, original in train.items()
        ]
    for name, output in files.items():
        freeze.dump_rows(args.out / name, output)
    for name, expected in checked.items():
        assert freeze.hash_file(SPLIT / name) == expected
    manifest = {
        "training_cases_screened": len(train), "validation_size": len(val), "test_size": len(test),
        "held_out_examples_exported": 0, "order_records": len(archive_rows),
        "simulation_examples_before_balance": len(examples), "simulation_examples": len(selected),
        "simulation_verdict_counts_before_balance": Counter(sim_verdicts.values()),
        "simulation_verdict_counts": Counter(sim_verdicts[jid] for jid in selected),
        "order_extraction_examples": len(extraction_rows), "extraction_action_case_counts": extraction_types,
        "review_entries": len(report), "review_entries_by_reason": reasons, **stats,
        "held_out_sha256": checked, "corpus_sha256": freeze.hash_file(CORPUS),
        "sha256": {name: freeze.hash_file(args.out / name) for name in files},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
