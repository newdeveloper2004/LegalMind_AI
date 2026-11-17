"""Parser for the consolidated-law PDFs published on pakistancode.gov.pk.

Every Act (and the Constitution) on Pakistan Code is a PDF with the same
layout: a CONTENTS list, then the body with run-in headings such as

    73. Compensation for loss or damage caused by breach of contract. When ...
    3[9A. Clean and healthy environment.__ Every person shall be ...]

and per-page amendment footnotes ("3Ins. by the Constitution (Twenty-sixth
Amendment) Act, 2024 ...") referenced from the text by markers like "3[".

`parse_pakistan_code_pdf(page_texts)` turns the page texts into a list of
units (sections/articles and schedules) with their part/chapter context and
the footnotes that apply to them. Footnote markers are removed from the
text; the amendment information is returned separately.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

PAGE_HEADER = re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.I)
# "1Subs. by ..." / "1 The word ..." - never "1[" or "1*", which are text markers
FOOTNOTE_LINE = re.compile(r"^(\d{1,3})\s?(?=[A-Z“\"'(])")
MARKER = re.compile(r"(?<![\w\[(./\-])(\d{1,3})(?=\[|\*)")
# A comma-separated run of footnote markers in front of a heading number
LEADING_MARKERS = re.compile(r"^((?:\d{1,3}\s*,\s*)+)(?=[\[{]?\d{1,4}[A-Z]{0,3}\.\s*[A-Z\[“\"'(])")
# Up to 4 digits: a footnote marker may be glued to the number ("1272." = note 1 + Art. 272).
# Leading "[", "{" are amendment brackets (the source has a few stray braces).
HEADING_START = re.compile(r"^[\[{\s]*(\d{1,4}[A-Z]{0,3})\.\s*[A-Z“\"'(\[]")
HEADING = re.compile(
    r"^[\[{\s]*(?P<num>\d{1,4}[A-Z]{0,3})\.\s*"
    r"(?P<title>[A-Z“\"'(\[][^\n]{0,250}?)"
    r"(?P<sep>[.:]\s*(?:_{1,}|—|–|⎯|―|‒|-{1,2})+\s*|\.\s*:+\s*|\s*:\s+(?=[(\[“\"A-Z])|\.\s+(?=[(\[“\"A-Z0-9])|\.$|\s*_{2,}\s*)"
    r"(?P<rest>.*)$"
)
OMITTED_HEADING = re.compile(r"^[\[{\s]*(?P<num>\d{1,4}[A-Z]{0,3})\.\s*\[\s*(?:\*|Omitted|Repealed)")
RANGE_HEADING = re.compile(
    r"^[\[{\s]*(?P<first>\d{1,4}[A-Z]{0,3})\s*(?:to|-|–)\s*(?P<last>\d{1,4}[A-Z]{0,3})\.\s*\[?\s*"
    r"(?P<what>Repealed|Omitted|Rep\.|Omitted\.)")
# "[185, Appellate jurisdiction of the Supreme Court. (1) ..." - comma typo in the source;
# only accepted when it is exactly the next expected number.
COMMA_HEADING = re.compile(r"^[\[{\s]*(?P<num>\d{1,4}[A-Z]{0,3}),\s+(?P<title>[A-Z][^.\n]{3,150})\.\s+(?P<rest>.*)$")
# trailing \d{0,2} swallows a footnote marker glued to the numeral ("CHAPTER VIII3")
PART_LINE = re.compile(r"^PART\s+([IVXLC]+[A-Z]?)\d{0,2}\b\.?\s*[-–—_.:]*\s*(.*)$")
CHAPTER_LINE = re.compile(r"^CHAPTER\s+([IVXLC]+[A-Z]?|\d+[A-Z]?)(?:(?<=[IVXLC])\d{1,2})?\b\.?\s*[-–—_.:]*\s*(.*)$")
ORDER_LINE = re.compile(r"^ORDER\s+([IVXLC]+[A-Z]?)\b\.?\s*[-–—_.:]*\s*(.*)$")
SCHEDULE_LINE = re.compile(
    r"^[\[*]*(?:THE\s+)?((?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+)?"
    r"SCHEDULE\b\.?\s*[-–—_.:]*\s*(.*)$")
ANNEX_LINE = re.compile(r"^[\[*]*ANNEX\b\.?\s*[-–—_.:]*\s*(.*)$")
APPENDIX_LINE = re.compile(r"^[\[*]*APPENDIX\s+([A-Z])\b\.?\s*[-–—_.:]*\s*(.*)$")
ARTICLE_REF_LINE =re.compile(r"^\[?\s*\[?((?:Article|Articles|Section|See)\b[^\]]{0,80})\]\s*$")
CLAUSE_START = re.compile(r"^(\(\w{1,5}\)|Explanation|Illustrations?|Provided|Exception|Note)\b")

AMENDING_LAW = re.compile(
    r"\b(?:by|vide)\s+(?:the\s+)?([A-Z][^;]{3,160}?(?:Act|Ordinance|Order|Amendment|Regulation)s?)"
    r"\s*,?\s*(?:No\.?\s*[\w.]+\s*(?:of\s*)?)?\(?\s*(\d{4})")
CONST_AMENDMENT = re.compile(r"Constitution\s*\(\s*([A-Za-z\-]+(?:\s+[A-Za-z\-]+)?)\s+Amendment\s*\)\s*(?:Act|Order)?,?\s*(\d{4})")
YEAR = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s):
    total, prev = 0, 0
    for ch in reversed(s.upper()):
        v = ROMAN.get(ch, 0)
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


def _num_key(num):
    m = re.match(r"(\d+)([A-Z]*)", num)
    return (int(m.group(1)), m.group(2)) if m else (0, "")


@dataclass
class Unit:
    kind: str                      # "section" | "schedule" | "preamble"
    number: str
    title: str
    lines: list = field(default_factory=list)
    part: str = ""
    part_title: str = ""
    chapter: str = ""
    chapter_title: str = ""
    related: str = ""              # e.g. "[Article 41 (3)]" printed under a schedule heading
    footnotes: list = field(default_factory=list)

    @property
    def text(self):
        return reflow(self.lines)


def reflow(lines):
    """Join hard-wrapped PDF lines; keep clauses/provisos on their own lines."""
    out, buf = [], ""
    pending_label = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if re.fullmatch(r"\(\w{1,5}\)|[ivx]{1,5}\)|\d{1,2}\.", ln):
            pending_label = ln           # a lone "(a)" printed in its own column
            continue
        if pending_label:
            ln = pending_label + " " + ln
            pending_label = ""
        if not buf:
            buf = ln
        elif CLAUSE_START.match(ln) or re.match(r"^\(\w{1,5}\)\s", ln):
            out.append(buf)
            buf = ln
        elif buf.endswith("-") and ln[:1].islower():
            buf = buf[:-1] + ln
        else:
            buf += " " + ln
    if pending_label:
        buf = (buf + " " + pending_label).strip()
    if buf:
        out.append(buf)
    text = "\n".join(re.sub(r"[ \t ]+", " ", p).strip() for p in out)
    return text.strip()


def _split_footnotes(lines, page_has_marker_one):
    """Return (body_lines, {n: footnote_text}) for one page.

    The footnote block starts at the last line that opens footnote 1. A line
    like "1Subs. by ..." (digit glued to a capitalised word) is unambiguous;
    "1 Subs. by ..." is only trusted when the page body carries a "1[" marker.
    """
    start = None
    for i, ln in enumerate(lines):
        m = FOOTNOTE_LINE.match(ln)
        if not m or m.group(1) != "1" or HEADING_START.match(ln):
            continue
        glued = re.match(r"^1[A-Z][a-z]", ln)
        if glued or page_has_marker_one:
            start = i
    if start is None:
        return lines, {}
    notes, current = {}, None
    for ln in lines[start:]:
        m = FOOTNOTE_LINE.match(ln)
        if m and (current is None or int(m.group(1)) == current + 1):
            current = int(m.group(1))
            notes[current] = ln[m.end():].strip()
        elif current is not None and ln:
            notes[current] += " " + ln
    return lines[:start], notes


def _prepare(page_texts):
    """Return [(page_no, cleaned_line, [footnote refs])] and {page: {n: text}}."""
    raw_pages = []
    for text in page_texts:
        lines = [ln.strip() for ln in (text or "").replace("\r", "").split("\n")]
        raw_pages.append([ln for ln in lines if not PAGE_HEADER.match(ln)])

    counts = Counter(ln for page in raw_pages for ln in set(page) if ln)
    repeated = {ln for ln, c in counts.items() if c > 5 and len(ln) > 3 and len(raw_pages) > 10}

    stream, footnotes = [], {}
    for p, lines in enumerate(raw_pages):
        joined = "\n".join(lines)
        has_one = bool(re.search(r"(?<![\w\[(./\-])1(?=\[|\*)", joined))
        body, notes = _split_footnotes(lines, has_one)
        footnotes[p] = notes
        for ln in body:
            if not ln or ln in repeated:
                continue
            refs = []
            lead = LEADING_MARKERS.match(ln)       # "7, 8112. Order to be made." -> notes 7, 8
            if lead:
                refs.extend(int(n) for n in re.findall(r"\d+", lead.group(1)))
                ln = ln[lead.end():]
            refs += [int(n) for n in MARKER.findall(ln)]
            clean = MARKER.sub("", ln)
            stream.append((p, clean, refs))
    return stream, footnotes


def _caps_title(stream, i, limit=3):
    """Collect up to `limit` following upper-case lines as a heading title."""
    parts, j = [], i
    while j < len(stream) and len(parts) < limit:
        ln = stream[j][1].strip()
        if ln and ln.upper() == ln and re.search(r"[A-Z]", ln) and not HEADING.match(ln) \
                and not PART_LINE.match(ln) and not CHAPTER_LINE.match(ln) and not SCHEDULE_LINE.match(ln):
            parts.append(ln)
            j += 1
        else:
            break
    return " ".join(parts), j


class _Heading:
    """Normalised view of a heading match (regular or omitted)."""

    def __init__(self, num, title, sep, rest):
        self.num, self.title, self.sep, self.rest = num, title, sep, rest
        self.strict = False        # True -> only accept as the very next number
        self.range_end = None      # last number of a "76 to 123. [Repealed]" block


LONE_NUMBER = re.compile(r"^[\[{\s]*\d{1,4}[A-Z]{0,3}\.\s*$")


def _match_heading(stream, i):
    """Try to match a run-in heading at line i, joining up to 2 wrapped lines.

    Some PDFs (e.g. the Penal Code) print the number on its own line:
    "302." / "Punishment of qatl-i-amd. Whoever commits ...".
    Returns (heading, index of the last line consumed).
    """
    line = stream[i][1].strip()
    if LONE_NUMBER.match(line) and i + 1 < len(stream):
        nxt = stream[i + 1][1].strip()
        if nxt and not nxt[:1].isdigit():
            joined = _match_heading_at(stream, i + 1, line + " " + nxt)
            if joined[0] is not None:
                return joined
        return None, i
    return _match_heading_at(stream, i, line)


def _match_heading_at(stream, i, line):
    rm = RANGE_HEADING.match(line)
    if rm:                                   # "76 to 123. [Repealed]"
        heading = _Heading(rm.group("first"), "Repealed" if "ep" in rm.group("what") else "Omitted", "", "")
        heading.range_end = rm.group("last")
        return heading, i
    if not HEADING_START.match(line):
        om = OMITTED_HEADING.match(line)
        if om:
            return _Heading(om.group("num"), "Omitted", "", line[om.end():].strip(" *]")), i
        cm = COMMA_HEADING.match(line)
        if cm:
            heading = _Heading(cm.group("num"), cm.group("title"), ",", cm.group("rest"))
            heading.strict = True
            return heading, i
        return None, i
    candidate = line
    for extra in range(3):
        m = HEADING.match(candidate)
        if m and len(m.group("title").split()) <= 40:
            return _Heading(m.group("num"), m.group("title"), m.group("sep"), m.group("rest")), i + extra
        om = OMITTED_HEADING.match(candidate)
        if om:
            return _Heading(om.group("num"), "Omitted", "", ""), i + extra
        nxt = i + extra + 1
        if nxt >= len(stream):
            break
        nxt_line = stream[nxt][1].strip()
        # never glue a wrapped title onto the next heading / CONTENTS entry / caps heading
        if (HEADING_START.match(nxt_line) or LONE_NUMBER.match(nxt_line) or PART_LINE.match(nxt_line)
                or CHAPTER_LINE.match(nxt_line) or (nxt_line.isupper() and len(nxt_line) > 3)):
            break
        candidate = candidate + " " + nxt_line
    return None, i


def _title_key(title):
    return re.sub(r"[^a-z]", "", (title or "").lower())[:15]


def _resolve_number(num, prev_key, max_gap=60, known=None, title=""):
    """Pick the reading of `num` that best continues the sequence.

    A footnote marker printed without a bracket is glued to the number
    ("154." is footnote 1 + Article 54), so leading digits may be dropped -
    but only when the shortened number is the next one expected (or is listed
    in CONTENTS while the literal number is not) and the literal reading would
    leave a gap. `known` maps CONTENTS numbers to title keys; a heading whose
    number and title both match CONTENTS may follow a gap of any size
    (e.g. CrPC 265N -> 337 after "266-336 [Omitted]").
    Returns (number, marker) or (None, None).
    """
    known = known or {}
    tkey = _title_key(title)

    def listed(cand):
        k = known.get(cand)
        return bool(k) and bool(tkey) and (k.startswith(tkey[:10]) or tkey.startswith(k[:10]))

    def gap_of(cand):
        key = _num_key(cand)
        return key[0] - prev_key[0] if key > prev_key else None

    literal_gap = gap_of(num)
    if literal_gap is not None and literal_gap > max_gap and not listed(num):
        literal_gap = None
    for cut in (1, 2):
        cand = num[cut:]
        if not cand[:1].isdigit() or cand.startswith("0"):
            break
        g = gap_of(cand)
        if g is None:
            continue
        next_expected = g <= 1 and (literal_gap is None or literal_gap > 2)
        contents_says_so = listed(cand) and not listed(num)
        if next_expected or contents_says_so:
            return cand, num[:cut]
    if literal_gap is not None:
        return num, ""
    return None, None


UNTITLED_SECTION = re.compile(r"^[\[{\s]*(\d{1,3}[A-Z]{0,2})\.\s*[—–⎯―\-]*\s*(.+)$")
ARTICLE_ONLY_LINE = re.compile(r"^(?:ARTICLE|Article)\s+(\d{1,3}[A-Z]?)\s*$")


def _parse_untitled(stream):
    """Fallback for instruments without section titles.

    Old President's Orders ("1.— (1) This Order may be called ...") and treaty
    schedules ("ARTICLE 18" on its own line) have no run-in headings, so the
    body is split on consecutive numbers instead. Section titles stay empty.
    """
    # Skip a CONTENTS list: start at the enacting words when they are present.
    begin = next((k for k, (_, ln, _) in enumerate(stream)
                  if re.search(r"\bWHEREAS\b|is hereby enacted|is pleased to make|make the following",
                               ln, re.I)), 0)
    units, prev, current = [], (0, ""), None
    for page, line, refs in stream[begin:]:
        s = line.strip()
        m = UNTITLED_SECTION.match(s)
        a = None if m else ARTICLE_ONLY_LINE.match(s)
        hit = m or a
        if hit:
            key = _num_key(hit.group(1))
            if key > prev and key[0] - prev[0] <= 3:
                current = Unit("section", hit.group(1), "")
                if m:
                    current.lines.append(m.group(2))
                units.append(current)
                prev = key
                continue
        if current is not None:
            current.lines.append(line)
    return units if len(units) >= 2 else []


def parse_pakistan_code_pdf(page_texts, body_start_hint=None):
    """Parse Pakistan Code PDF page texts into a list of Unit objects."""
    stream, footnotes = _prepare(page_texts)

    # ---- locate the start of the body (skip CONTENTS) -----------------------
    start = None
    for i in range(len(stream)):
        m, end = _match_heading(stream, i)
        if not m:
            continue
        has_text = m.rest.strip() or "_" in m.sep or "—" in m.sep
        number, _ = _resolve_number(m.num, (0, ""), max_gap=2)
        if has_text and number:
            start = i
            break
    if start is None:
        return _parse_untitled(stream)
    # CONTENTS: number -> title key ("1." + title on the same or the next line)
    contents = {}
    for k in range(start):
        cm_ = re.match(r"^[\[{\s]*(\d{1,4}[A-Z]{0,3})\.\s*(.*)$", stream[k][1].strip())
        if cm_:
            title = cm_.group(2) or (stream[k + 1][1] if k + 1 < start else "")
            contents.setdefault(cm_.group(1), _title_key(title))

    # Walk back to pick up the PART/CHAPTER lines and the preamble before section 1.
    pre_start = start
    preamble_at = None
    for j in range(start - 1, max(start - 150, -1), -1):
        ln = stream[j][1].strip()
        # any "N." line here is a CONTENTS entry - never walk back into the contents
        if ln.upper().startswith("CONTENTS") or re.match(r"^[\[{\s]*\d{1,4}[A-Z]{0,3}\.", ln):
            break
        if re.match(r"^(PREAMBLE|Preamble)\b", ln):
            preamble_at = j
            break
        if PART_LINE.match(ln) or CHAPTER_LINE.match(ln):
            pre_start = j

    units = []
    part = part_title = chapter = chapter_title = ""
    current = None
    prev_key = (0, "")
    in_schedule = False
    order_prefix = ""

    def add_refs(unit, page, refs):
        for n in refs:
            note = footnotes.get(page, {}).get(n)
            if note and note not in unit.footnotes:
                unit.footnotes.append(note)

    # preamble = from the "Preamble" line up to the first PART/CHAPTER/all-caps heading
    if preamble_at is not None:
        pre = Unit("preamble", "Preamble", "Preamble")
        j = preamble_at
        while j < start:
            p, ln, refs = stream[j]
            s = ln.strip()
            if j > preamble_at and (PART_LINE.match(s) or CHAPTER_LINE.match(s)
                                    or (s.isupper() and len(s.split()) <= 8)):
                break
            text = re.sub(r"^(?i:preamble)\s*[:.\-_]*\s*", "", s)
            if text:
                pre.lines.append(text)
            add_refs(pre, p, refs)
            j += 1
        pre_start = j
        if pre.lines:
            units.append(pre)

    i = pre_start
    while i < len(stream):
        page, line, refs = stream[i]
        s = line.strip()

        # ---- structural headings -----------------------------------------
        sched = SCHEDULE_LINE.match(s)
        annex = ANNEX_LINE.match(s)
        appendix = APPENDIX_LINE.match(s)
        if (sched or annex or appendix) and i >= start and units:
            in_schedule = True
            order_prefix = ""
            if sched:
                ordinal = (sched.group(1) or "").strip().title()
                number = f"{ordinal} Schedule" if ordinal else "Schedule"
                inline_title = sched.group(2).strip(" .-_—")
            elif appendix:                    # CPC forms: "APPENDIX A - PLEADINGS"
                number, inline_title = f"Appendix {appendix.group(1)}", appendix.group(2).strip(" .-_—")
            else:
                number, inline_title = "Annex", annex.group(1).strip(" .-_—")
            j = i + 1
            related = ""
            ref = re.fullmatch(r"[\[(]?((?:Article|Section|See)s?\b[^)\]]*)[)\]]?", inline_title)
            if ref:                       # "ANNEX (Article 2A)"
                related, inline_title = ref.group(1), ""
            # "[Article 41 (3)]" printed under the heading names the parent Article
            while j < len(stream) and ARTICLE_REF_LINE.match(stream[j][1].strip()) and j - i <= 2:
                related = ARTICLE_REF_LINE.match(stream[j][1].strip()).group(1)
                j += 1
            extra, k = _caps_title(stream, j)
            if not extra and not inline_title and j < len(stream):
                nxt = stream[j][1].strip()
                if 0 < len(nxt.split()) <= 20 and not HEADING_START.match(nxt):
                    extra, k = nxt.rstrip("."), j + 1
            title = " ".join(x for x in (inline_title, extra) if x).strip()
            current = Unit("schedule", number, title, part=part, part_title=part_title, related=related)
            add_refs(current, page, refs)
            units.append(current)
            i = max(k, i + 1)
            continue

        pm = PART_LINE.match(s)
        if pm and not in_schedule:
            part = pm.group(1)
            inline = pm.group(2).strip()
            extra, j = _caps_title(stream, i + 1)
            part_title = " ".join(x for x in (inline, extra) if x).strip().title()
            chapter = chapter_title = ""
            i = max(j, i + 1)
            continue

        cm = CHAPTER_LINE.match(s)
        if cm and not in_schedule:
            chapter = cm.group(1)
            inline = cm.group(2).strip()
            extra, j = _caps_title(stream, i + 1)
            chapter_title = " ".join(x for x in (inline, extra) if x).strip().title()
            i = max(j, i + 1)
            continue

        om = ORDER_LINE.match(s) if in_schedule else None
        if om:
            order_prefix = f"O{roman_to_int(om.group(1))}"
            inline = om.group(2).strip()
            extra, j = _caps_title(stream, i + 1)
            title = " ".join(x for x in (inline, extra) if x).strip().title()
            current = Unit("section", order_prefix, title or f"Order {om.group(1)}",
                           part=part, part_title=part_title, chapter="Order " + om.group(1),
                           chapter_title=title)
            units.append(current)
            prev_key = (0, "")
            i = max(j, i + 1)
            continue

        # ---- section / article heading -----------------------------------
        if i >= start and (not in_schedule or order_prefix):
            m, end = _match_heading(stream, i)
            if m:
                number, glued_marker = _resolve_number(m.num, prev_key, max_gap=1 if m.strict else 60,
                                                       known=None if m.strict else contents, title=m.title)
                if number:
                    key = _num_key(number)
                    if m.range_end:
                        key = _num_key(m.range_end)
                        number = f"{number}-{m.range_end}"
                    if order_prefix:
                        number = f"{order_prefix}-r{number}"
                        ch, ch_title = current.chapter, current.chapter_title
                    else:
                        ch, ch_title = chapter, chapter_title
                    current = Unit("section", number, m.title.strip(" .[]“”\""),
                                   part=part, part_title=part_title, chapter=ch, chapter_title=ch_title)
                    rest = m.rest.strip()
                    if rest:
                        current.lines.append(rest)
                    if glued_marker:
                        add_refs(current, page, [int(glued_marker)])
                    for k in range(i, end + 1):
                        add_refs(current, stream[k][0], stream[k][2])
                    units.append(current)
                    prev_key = key
                    i = end + 1
                    continue

        # ---- body text -----------------------------------------------------
        if current is not None and i >= start:
            current.lines.append(line)
            add_refs(current, page, refs)
        i += 1

    return [u for u in units if u.kind != "section" or u.lines or u.title]


# --------------------------------------------------------------------------
# Amendment helpers
# --------------------------------------------------------------------------
def amendments_from_footnotes(footnotes):
    """Return a list of (amending_law, year) tuples found in footnote texts."""
    found = []
    for note in footnotes:
        for m in AMENDING_LAW.finditer(note):
            law = " ".join(m.group(1).split())
            found.append((law, int(m.group(2))))
        if not AMENDING_LAW.search(note):
            years = [int(y) for y in YEAR.findall(note)]
            if years:
                found.append(("", max(years)))
    return found


def constitutional_amendments(footnotes):
    """Return [(\"Eighteenth Amendment\", 2010), ...] sorted by year."""
    found = set()
    for note in footnotes:
        for m in CONST_AMENDMENT.finditer(note):
            found.add((m.group(1).strip().title() + " Amendment", int(m.group(2))))
    return sorted(found, key=lambda x: x[1])
