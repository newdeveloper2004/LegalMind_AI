"""Reviewed anchors and stricter tail recovery for the expanded JudgeSim release."""
from __future__ import annotations

import re

from rebuild_structured_dataset import (ACTIVE, BAIL, CLOSING, DEADLINE, MODIFY, NOT_OWN,
                                        PASSIVE, REMAND, SIGNATURE, folded_span, literal_sentences)

EXPANDED_FORMAL = re.compile(
    r"\b(?P<scope>(?:(?:the|this|these|both|all|captioned|instant|connected|present)\s+)*"
    r"(?:(?:civil|criminal|jail|writ|constitutional|review|miscellaneous|regular|first|second)\s+){0,4}"
    r"(?:appeals?|petitions?|revisions?|references?|applications?)"
    r"(?:\s+(?:nos?\.?\s*)?[\d]+(?:[./-][\w-]+)*(?:\s+of\s+\d{4})?)?)"
    r"\s+(?:(?:is|are)\s+converted\s+into\s+(?:an?\s+)?appeals?\s+and\s+)?"
    r"(?:(?:is|are|stand(?:s)?)\s+)?(?:(?:hereby|accordingly|therefore)\s+)*"
    r"(?P<verb>disallowed|disposed\s+off|disposed\s+of|partially allowed|partly allowed|allowed|dismissed|accepted)"
    r"\b", re.I,
)
OWN_RESULT = re.compile(
    r"\b(?:leave (?:to appeal )?(?:is |stands )?(?:declined|refused)|"
    r"the (?:petition|appeal) (?:fails|succeeds)\b|"
    r"(?:the matter|the case) (?:is|be) (?:hereby )?(?:referred|remitted|entrusted) to|"
    r"(?:the case|the matter|the complaint) (?:is|shall be) deemed (?:to be )?pending|"
    r"(?:we|i) (?:allow|accept|dismiss|reject)|"
    r"(?:our|my) short order of (?:even date|the same date))\b", re.I,
)
STAMP = re.compile(
    r"(?:\bJUDGE\s*[,./-]?\s*JUDGE\b|\bCHIEF JUSTICE\s*[,./-]?\s*JUDGE\b|"
    r"\b(?:Approved|Not approved)\s+for\s+(?:reporting|Reporting)\b|"
    r"\bAnnounced\s+in\s+(?:the\s+)?open\s+Court\s+on\b|"
    r"\bUploaded\s+[Bb]y\s*:)", re.I,
)
CONTEXT_MARK = re.compile(
    r"\b(?:brief\s+(?:and relevant\s+)?facts|the facts (?:giving rise|leading)|"
    r"facts relevant to (?:the|this)|facts of the case (?:are|in brief)|"
    r"this (?:criminal|civil|constitutional|writ|tax|jail)?\s*(?:appeal|petition|revision|reference) "
    r"(?:has been|is|is directed|arises|challenges|seeks|came)|"
    r"through (?:this|the instant|the present)|(?:the )?appellant (?:has|filed|challenges|facts))\b", re.I,
)
HISTORICAL = re.compile(
    r"\b(?:earlier|had|quoted|would be|ought to be|referred to above|case reported as|"
    r"precedent|by the trial court|by the high court|learned counsel requested)\b", re.I,
)
COURT_ACTIONS = re.compile(
    r"\b(?:stands? (?:allowed|dismissed|modified|disposed of)|"
    r"(?:is|are) (?:hereby )?(?:remanded|remitted|acquitted|set aside)|"
    r"(?:this|instant|captioned|these) (?:civil |criminal |writ )?(?:appeal|revision|petition)s? "
    r"(?:is |are )?(?:hereby )?(?:allowed|dismissed|disposed of))\b", re.I,
)
EARLY_STOP = re.compile(
    r"\b(?:(?:we|i) (?:have )?heard|arguments heard|heard\.\s+record\s+perused|"
    r"perusal of the record (?:reveals|shows)|in view of the (?:above|foregoing)|"
    r"(?:we|i) (?:find|hold|conclude|are of the view))\b", re.I,
)


def formal_items(order):
    items = []
    for sentence in literal_sentences(order):
        if NOT_OWN.search(sentence):
            continue
        for match in EXPANDED_FORMAL.finditer(sentence):
            verb = " ".join(match["verb"].casefold().split())
            if verb in {"disallowed", "dismissed"}:
                verdict = "Dismissed"
            elif verb in {"disposed of", "disposed off"}:
                verdict = "Disposed with directions"
            elif verb in {"partly allowed", "partially allowed"}:
                verdict = "Partly allowed"
            else:
                verdict = "Allowed"
            # The expanded grammar is for short final-order declarations. Reject ambiguous
            # references to earlier proceedings elsewhere in the same clause.
            before = sentence[max(0, match.start() - 70):match.start()]
            after = sentence[match.end():match.end() + 65]
            if HISTORICAL.search(before) or re.match(r"\s+(?:by the|vide|on\s+\d)", after, re.I):
                continue
            items.append({"scope": match["scope"], "verdict": verdict, "quote": match[0]})
    return items


def fallback_order_span(text):
    """Recover signed final orders whose formatting obscured the first pass's cue."""
    window = max(0, len(text) - 3850)
    last_action = []
    last_seen = window
    # The literal clause boundaries intentionally retain layout and case of the archive.
    for sentence in literal_sentences(text[window:]):
        start = text.find(sentence, last_seen)
        if start < 0:
            continue
        last_seen = start + len(sentence)
        stamp = STAMP.search(sentence)
        if stamp:
            sentence = sentence[:stamp.start()].rstrip()
        if not sentence or len(sentence) > 1500 or NOT_OWN.search(sentence):
            continue
        marker = (PASSIVE.search(sentence) or ACTIVE.search(sentence) or COURT_ACTIONS.search(sentence)
                  or OWN_RESULT.search(sentence))
        direct = formal_items(sentence)
        if not marker and not direct and not (CLOSING.search(sentence[:135])
                                                and (REMAND.search(sentence) or MODIFY.search(sentence) or BAIL.search(sentence))):
            continue
        if HISTORICAL.search(sentence[:115]) and not CLOSING.search(sentence[:155]) and not direct:
            continue
        # The final current-order language must be near a signature or document end.
        if len(text) - last_seen > 1550:
            continue
        last_action.append((start, start + len(sentence), bool(marker or direct)))
    if not last_action:
        return None
    anchor, anchor_end, _ = last_action[-1]
    near = [start for start, end, explicit in last_action if anchor - start <= 690 and explicit]
    if not near:
        return None
    begin = near[0]
    footer = STAMP.search(text, anchor_end, min(len(text), anchor + 1500))
    signed = SIGNATURE.search(text, anchor_end, min(len(text), anchor + 1500))
    ends = [hit.start() for hit in (footer, signed) if hit]
    end = min(ends) if ends else len(text)
    passage = text[begin:end].strip()
    if not 20 <= len(passage) <= 1820 or not 5 <= len(passage.split()) or end - anchor_end > 1100:
        return None
    # Some OCR pages place the signature before the text and reverse clause order.
    # A source quote from those pages is unsuitable for supervised ordering.
    if re.search(r"\([^()]{3,75}\)\s*(?:JUDGE|CHIEF JUSTICE)\b", passage[:130], re.I):
        return None
    return begin, begin + len(passage)


def reviewed_order_span(text, entries):
    """Use individually checked quotations to locate a longer operative passage."""
    tail_at = max(0, len(text) - 5300)
    anchors = [folded_span(text, item[1], tail_at) for item in entries]
    anchors.extend(folded_span(text, item[3], tail_at) for item in entries if len(item) > 3)
    if any(hit is None for hit in anchors):
        return None
    left, right = min(hit.start() for hit in anchors), max(hit.end() for hit in anchors)
    parts = list(literal_sentences(text[max(0, left - 400):]))
    begin = left
    end = right
    for part in parts:
        pos = text.find(part, max(0, left - 400))
        if left >= pos >= left - 200 and pos + len(part) >= left:
            begin = pos
        if right >= pos >= begin and pos + len(part) >= right:
            end = pos + len(part)
            break
    prev = list(CLOSING.finditer(text, max(0, begin - 255), begin))
    if prev and not NOT_OWN.search(text[prev[-1].start():begin]):
        begin = prev[-1].start()
    # Carry the final disposition if it follows a checked operative direction.
    stop = STAMP.search(text, right, min(len(text), right + 840))
    if stop and stop.start() - begin <= 2050:
        end = max(end, stop.start())
    passage = text[begin:end].strip()
    if len(passage) > 2180:
        return None
    return begin, begin + len(passage)


def reviewed_actions(order, entries):
    result = []
    for kind, anchor, *extra in entries:
        hit = folded_span(order, anchor)
        if hit is None:
            raise ValueError(f"Missing reviewed order text: {anchor}")
        item = {"type": kind, "quote": hit[0]}
        if kind == "deadline":
            deadline = DEADLINE.search(hit[0])
            item["deadline"] = deadline[0] if deadline else hit[0]
        if extra:
            recipient = folded_span(hit[0], extra[0])
            if recipient is None:
                raise ValueError(f"Missing reviewed recipient: {extra[0]}")
            item["recipient"] = recipient[0]
        if len(extra) > 1:
            linkage = folded_span(order, extra[1])
            if linkage is None:
                raise ValueError(f"Missing reviewed scope: {extra[1]}")
            item["scope_evidence"] = linkage[0]
        result.append(item)
    return result


def extra_facts(source, order_at):
    end = min(order_at - 100, len(source) // 2, 4300)
    if end < 245:
        return []
    cue = CONTEXT_MARK.search(source, 0, min(end, 2400))
    if cue is None:
        return []
    start = cue.start()
    if stop := EARLY_STOP.search(source, start, end):
        end = stop.start()
    result = []
    count = 0
    for sentence in literal_sentences(source[start:end]):
        if (sentence.rstrip('”"').endswith((".", "?", "!")) is False
                or COURT_ACTIONS.search(sentence) and not HISTORICAL.search(sentence)):
            break
        if STAMP.search(sentence) or CLOSING.search(sentence[:70]):
            break
        count += len(sentence.split())
        if count > 225:
            break
        result.append(sentence)
    return result if count >= 35 and result else []
