"""Recover additional training targets from explicit operative language."""
from __future__ import annotations

import re

REQUEST = r"(?:appeals?|(?:writ|bail|revision)\s+petitions?|petitions?|(?:civil|criminal)\s+(?:revision|miscellaneous|application)|revisions?|references?|applications?)"
PLURAL = re.compile(r"(?i)\b(?:appeals|petitions|revisions|references|applications)\b")
BAIL_REQUEST = re.compile(
    r"(?i)\b(?:(?:pre|post)[- ]arrest bail|(?:seek\w*|apply\w*|apply\s+for|cancellation of|"
    r"grant of|release on)\s+(?:the\s+)?bail|bail (?:petition|application|before arrest|after arrest))\b"
)
CUE = re.compile(
    r"(?i)\b(?:in (?:the |this )?(?:light|view) of (?:the )?(?:above|foregoing|aforesaid|what has been discussed)|"
    r"for (?:the |what has been )?(?:reasons|discussion|discussed)(?:\b[^.\n]{0,90})?|"
    r"for what has been (?:discussed|stated) above|(?:the )?(?:upshot|net result|nutshell) of (?:the )?"
    r"(?:above|foregoing)|accordingly|resultantly|consequently|therefore|hence|"
    r"with (?:the|these|above) (?:above )?(?:observations|directions))\b"
)
FOOTER = re.compile(r"(?im)\n\s*(?:(?:chief justice|judges?|chairman|member)\b(?:\s|[,.*])|"
                    r"approved for reporting\b|announced in (?:open )?court\b|dictated on\b)")
VERB = r"(?:(?:partly|partially)\s+allowed|allowed\s+in\s+part|allowed|accepted|dismissed|rejected|disposed\s+of)"
PRIMARY = re.compile(
    rf"\b(?P<scope>{REQUEST})(?P<gap>[^.;\n!?]{{0,110}}?)\s+(?:is|are|stands?|shall stand)\s*[,;]?\s*"
    rf"(?:(?:hereby|accordingly|therefore|consequently|resultantly|thus)\s*[,;]?\s*)*"
    rf"(?P<action>{VERB})\b|"
    rf"\b(?P<prescope>{REQUEST})[^.;\n!?]{{0,95}}?\b(?:has no (?:force|merit)|is devoid of merits?|"
    rf"(?:is|are)\s+not\s+maintainable)[^.;\n!?]{{0,75}}?\b(?:hence|therefore|accordingly|resultantly)\s*[,]?\s*"
    rf"(?P<neg>dismissed)\b", re.I
)
OWN_BAIL = {
    "Bail granted": re.compile(
        r"(?i)\b(?:(?:is|are)\s+(?:hereby\s+)?(?:admitted|enlarged|released)\s+(?:to|on)\s+"
        r"(?:(?:pre|post)[- ]arrest\s+)?bail|(?:we|I) (?:hereby )?grant\s+(?:(?:pre|post)[- ]arrest\s+)?bail|"
        r"(?:pre[- ]arrest\s+)?(?:interim\s+)?bail\s+(?:already\s+)?granted[^;.!?]{0,125}\bis\s+(?:hereby\s+)?confirmed)\b"
    ),
    "Bail cancelled": re.compile(
        r"(?i)\bbail(?:\s+(?:already\s+)?granted)?[^;.!?]{0,160}\b(?:is|are)\s+(?:hereby\s+)?"
        r"(?:cancelled|canceled|recalled|withdrawn)\b"
    ),
    "Bail refused": re.compile(r"(?i)\b(?:bail (?:is|stands) (?:hereby )?(?:refused|declined|denied)|"
                              r"not entitled to (?:the )?(?:concession of )?(?:(?:pre|post)[- ]arrest )?bail)\b")
}
REMAND = re.compile(
    r"(?i)\b(?:(?:case|matter|record|appeals?|revision|petition|application)\s+(?:is|are|be)\s+"
    r"(?:hereby\s+)?(?:remanded(?:\s+back)?|remitted(?:\s+back)?|sent\s+back|returned)\s+to|"
    r"(?:we|I)\s+(?:therefore\s+|hereby\s+)?(?:remand|remit|send back)\s+(?:the|this)\s+"
    r"(?:case|matter|appeals?|record|revision|petition)\s+to|"
    r"(?:I am|we are)\s+inclined to remand\s+(?:the|this)\s+(?:case|matter)\s+to)\s+"
    r"(?P<forum>(?:the\s+)?(?:learned\s+)?(?:trial (?:court|judge)|revisional (?:court|authority)|"
    r"appellate (?:court|tribunal|authority)|additional sessions judge|sessions judge|"
    r"senior civil judge|civil judge|high court|investigating agency|"
    r"(?:appropriate|competent) (?:court|authority)|respondent\s+(?:no\.?\s*)?\d+|authority|tribunal))?\b"
)
FRESH_INQUIRY = re.compile(
    r"(?i)\b(?:the\s+)?(?P<forum>competent authority|respondents?)\s+(?:shall|must|is directed to)\s+"
    r"(?:initiate|hold|conduct|decide)\s+(?:a\s+)?(?:fresh|de novo)\s+(?:inquiry|enquiry)\b"
)
SET_ASIDE = re.compile(r"(?i)\b(?:set[ -]aside|quash(?:ed)?)\b")
CHALLENGED = re.compile(r"(?i)\b(?:impugned|challenged|under challenge|under appeal)\b")
PARTIAL = re.compile(r"(?i)\b(?:except|insofar as|in so far as|only to the extent|part(?:ly|ially)|in part)\b")
MAJORITY = re.compile(r"(?i)\b(?:order of the bench|order of the court|majority (?:of|judgment)|dissenting (?:note|opinion))\b")
HISTORICAL = re.compile(
    r"(?i)\b(?:had (?:already )?(?:been|dismissed|accepted)|was previously|was earlier|"
    r"if (?:the|this)\s+\w+\s+(?:is|are)|(?:trial|lower|appellate) court (?:had|has)|"
    r"case (?:reported|cited) (?:as|at))\b"
)
FRESH_DECISION = re.compile(r"(?i)\b(?:afresh|fresh\s+(?:hearing|decision|report|determination)|"
                            r"re[ -]determination|re[ -]trial|proceed (?:afresh|further)|"
                            r"to decide|new hearing|for hearing|after verifying|to determine)\b")
QUESTIONS = re.compile(r"(?i)\b(?:observe|observations|clarif(?:y|ied)|dispose[ds]? of)\b")
IMPORTANT_EXTRA = re.compile(
    r"(?i)\b(?:grant(?:ed)?\s+(?:the|one|an)|direct(?:s|ed)?\s+(?:the|respondent)|"
    r"(?:shall|must)\s+(?:appear|pay|refund|reimburse|restore|reinstate|consider|make|issue|decide|provide|"
    r"process|determine|conduct|hold|submit|hand over|be paid|be released|continue|refund)|"
    r"reinstat\w+|compensat\w+\s+(?:shall|is|were)|decreed|partly\s+allowed)\b"
)
FURTHER_RELIEF = re.compile(
    r"(?i)\b(?:is\s+declared\s+that|(?:is|are)\s+directed\s+to|"
    r"(?:application|suit|claim|cross[- ]appeal)\b[^.;\n]{0,70}\b(?:is|stands)\s+"
    r"(?:hereby\s+)?(?:allowed|accepted|dismissed)|"
    r"(?:mandatory|permanent)\s+injunction|shall\s+be\s+(?:entitled|restored|reinstated)|"
    r"shall\s+(?:stand\s+)?(?:restored|reinstated)|deemed\s+(?:to\s+be\s+)?pending)\b"
)
DIRECTED = (
    (re.compile(r"(?i)\b(?:opportunity|permission)\s+(?:is\s+)?granted.{0,85}\b(?:to|for)\s+cross[- ]examin"), "Permit cross-examination of the prosecution witnesses and continue the trial."),
    (re.compile(r"(?i)\b(?:decide|determine)\s+(?:the|their|his|her|its|said|pending)\s+(?:pending\s+)?(?:representation|application)\b"), "Direct the competent authority to decide the pending request."),
)
ACQUIT = re.compile(r"(?i)\b(?:(?:appellants?|accused)\b[^.;\n]{0,45}\b(?:is|are)\s+(?:hereby\s+)?acquitted|"
                    r"(?:we|I)\s+(?:hereby\s+)?acquit\s+(?:the\s+)?(?:appellants?|accused))\b")
VERDICT_WORDS = {
    "allowed":"Allowed", "accepted":"Allowed", "dismissed":"Dismissed","rejected":"Dismissed",
    "disposed of":"Disposed with directions","partly allowed":"Partly allowed",
    "partially allowed":"Partly allowed","allowed in part":"Partly allowed",
}


def clean(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.casefold()))


def body(source):
    tail=source[-11000:]
    # Use the last actual signature area. Earlier signatures may belong to a quoted order.
    stamps=list(FOOTER.finditer(tail,max(0,len(tail)-1300)))
    if stamps:
        first=stamps[0]
        if not PRIMARY.search(tail[first.end():]) and not REMAND.search(tail[first.end():]):
            tail=tail[:first.start()]
    if (majority:=list(MAJORITY.finditer(tail))):
        last=majority[-1]
        if "order of the" in last[0].casefold():
            tail=tail[last.start():]
    return tail.rstrip()


def passage_for(tail, match):
    start=match.start()
    prior=tail[max(0,start-330):start]
    cues=list(CUE.finditer(prior))
    if cues:
        start-=len(prior)-cues[-1].start()
    else:
        start=max(tail.rfind(". ",0,start)+2,tail.rfind("\n",0,start)+1,0)
    return tail[start:].strip()


def credible(tail, match, *, own_action=False):
    if len(tail)-match.end()>1550:
        return False
    prior=tail[max(0,match.start()-195):match.start()]
    after=tail[match.start():match.end()]
    if HISTORICAL.search(after):
        return False
    if HISTORICAL.search(prior[-55:]) and not CUE.search(prior[-55:]):
        return False
    return bool(own_action or CUE.search(prior+after) or "hereby" in after.casefold()
                or len(tail)-match.end()<=235)


def named_forum(label, facts):
    if not label:
        return ""
    scope=re.sub(r"(?i)^(?:(?:the|learned)\s+)+","",label).strip()
    if f" {clean(scope)} " in f" {clean(facts)} ":
        return scope


def recover(meta, facts, source, baseline):
    """Return a target and a verbatim order passage, or leave the case for review."""
    tail=body(source)
    if not tail:
        return None
    primary=[m for m in PRIMARY.finditer(tail) if credible(tail,m)]
    if primary:
        # Where a case disposes of dependent CMs, keep the principal decision in view.
        mains=[m for m in primary if "applications" not in (m["scope"] or m["prescope"] or "").casefold()]
        current=(mains or primary)[-1]
        tag=VERDICT_WORDS[" ".join((current["action"] or current["neg"]).casefold().split())]
        order=passage_for(tail,current)
    else:
        current,tag,order=None,None,""
    if BAIL_REQUEST.search(facts):
        bail = [(m,outcome) for outcome,pattern in OWN_BAIL.items() for m in pattern.finditer(tail)
                if credible(tail,m,own_action=True)
                and not re.search(r"(?i)\bif\s+(?:the|his|her|their)\s*$",tail[max(0,m.start()-50):m.start()])]
        if bail:
            match,outcome=max(bail,key=lambda x:x[0].start())
            related={"Bail granted":{"Allowed","Bail granted"},"Bail refused":{"Dismissed","Bail refused"},
                     "Bail cancelled":{"Allowed","Bail cancelled"}}
            if baseline in related[outcome] and len({o for _,o in bail})==1:
                evidence=passage_for(tail,match)
                if PARTIAL.search(evidence):
                    return None
                remedy={"Bail granted":"Grant bail.","Bail refused":"Refuse bail.","Bail cancelled":"Cancel bail."}
                return outcome, remedy[outcome], evidence, "bail_order"
        if tag=="Dismissed" and baseline=="Dismissed" and (
            re.search(r"(?i)\b(?:instant|this|present)\s+bail\s+(?:petition|application)\b",order)
            or re.search(r"(?i)\b(?:concession|enlargement|entitl\w*)\b[^.]{0,110}\bbail\b",tail[-2200:])
        ) and not IMPORTANT_EXTRA.search(order):
            return "Bail refused","Refuse bail.",order,"bail_application_dismissed"
    if baseline=="Remanded" or (tag=="Allowed" and baseline=="Allowed"):
        remands=[m for m in REMAND.finditer(tail) if credible(tail,m,own_action=True)]
        if remands:
            match=remands[-1]
            evidence=passage_for(tail,match)
            before=tail[max(0,match.start()-260):match.start()]
            if tag in {None,"Allowed","Disposed with directions"} and (
                FRESH_DECISION.search(evidence) or SET_ASIDE.search(before+evidence) or tag=="Allowed"
            ) and len(evidence)<=1800 and not PARTIAL.search(evidence) and not MAJORITY.search(evidence):
                forum=named_forum(match["forum"],facts)
                destination=f" to the {forum}" if forum else ""
                remedy=(f"Set aside the challenged decision and return the matter{destination} for a fresh decision."
                        if SET_ASIDE.search(before+evidence) else f"Return the matter{destination} for a fresh decision.")
                # Keep any nearby set-aside instruction inside the corroborating passage.
                if SET_ASIDE.search(before) and not SET_ASIDE.search(evidence):
                    evidence=(before+tail[match.start():]).strip()
                return "Remanded", remedy, evidence, "remand_order"
        inquiry=list(FRESH_INQUIRY.finditer(order))
        if inquiry and tag=="Allowed" and SET_ASIDE.search(order) and not PARTIAL.search(order):
            return "Remanded","Set aside the challenged decision and direct a fresh inquiry.",order,"fresh_inquiry_order"
    if baseline=="Acquitted":
        acquittal=[m for m in ACQUIT.finditer(tail) if credible(tail,m,own_action=True)]
        if acquittal:
            evidence=passage_for(tail,acquittal[-1])
            if not PARTIAL.search(evidence) and not re.search(r"(?i)\b(?:other appellant|appellant no\.?\s*\d+|respondent no\.?\s*\d+)",evidence):
                return "Acquitted","Acquit the accused.",evidence,"acquittal_order"
    if not current or tag!=baseline or PARTIAL.search(order) or len(order)>1600:
        return None
    if re.search(r"(?i)\b(?:not pressed|withdrawn|infructuous|disposed of as|subject to modification)\b",order) and tag!="Disposed with directions":
        return None
    if re.search(r"(?i)\b(?:quoted as under|is reproduced as under|judgment is reserved)\b",order):
        return None
    scope=current["scope"] or current["prescope"]
    scoped=current[0]
    supplementary=tail[current.end():]
    if PLURAL.search(scope) or re.search(r"(?i)\b(?:both|all|connected)\b",scoped):
        if not PLURAL.search(facts) or re.search(r"(?i)\b(?:whereas|while)\b[^.\n]{0,100}\b"+VERB+r"\b",order):
            return None
        group=scope.casefold()
        if tag=="Dismissed" and not IMPORTANT_EXTRA.search(order):
            return tag,f"Dismiss the connected {group}.",order,"same_outcome_multiple_requests"
        if (tag=="Allowed" and SET_ASIDE.search(order) and CHALLENGED.search(order)
                and not IMPORTANT_EXTRA.search(order) and not FURTHER_RELIEF.search(supplementary)):
            return tag,f"Allow the connected {group} and set aside the challenged decision.",order,"same_outcome_multiple_requests"
        return None
    if tag=="Dismissed" and not IMPORTANT_EXTRA.search(order) and not MAJORITY.search(order):
        return tag,"Dismiss the request.",order,"dismissal_order"
    if (tag=="Allowed" and SET_ASIDE.search(order) and CHALLENGED.search(order)
                and not IMPORTANT_EXTRA.search(order) and not FURTHER_RELIEF.search(supplementary)):
        return tag,"Allow the request and set aside the challenged decision.",order,"set_aside_order"
    if tag=="Disposed with directions" and QUESTIONS.search(order):
        for trigger,remedy in DIRECTED:
            if trigger.search(order):
                return tag,remedy,order,"express_directions"
    return None
