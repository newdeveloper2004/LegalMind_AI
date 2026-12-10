"""Stage 1b: group positioned lines into clauses, each with text, heading, page and highlight boxes."""
import re

TOP = re.compile(r"^(?P<num>\d{1,2})[.)]\s+(?=[A-Z(\u201c\"'])")
SUB = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})[.)]?\s+(?=[A-Z(\u201c\"'])")
ART = re.compile(r"^(ARTICLE|SECTION|CLAUSE|SCHEDULE|ANNEXURE|ANNEX|APPENDIX)\s+[\dIVXLC]+\b", re.I)
LETTER = re.compile(r"^\(([a-z]|[ivx]{1,4})\)\s+")
WITNESS = re.compile(r"^(IN WITNESS|SIGNED|EXECUTED|SIGNATURES?\b)", re.I)
INLINE_HEAD = re.compile(r"^([A-Z][A-Za-z0-9 ,&/'\u2019-]{2,50}?)[.:\u2013\u2014-]\s+(?=[A-Z])")
MAX_WORDS, SPLIT_TO, MIN_WORDS = 320, 250, 6

def _words(t): return len(t.split())

def _heading_only(text, line):
    """True for short title-like lines ('1. TERM AND RENT', 'INDEMNITY', 'ARTICLE 4')."""
    rem = TOP.sub("", text, count=1) if TOP.match(text) else text
    if ART.match(text) and _words(text) <= 8:
        return True
    if _words(rem) > 8 or rem.rstrip().endswith((".", ";", ",")) :
        return False
    if TOP.match(text):
        return True
    return rem.isupper() or (line["bold"] and _words(rem) <= 6)

SMALL = {"and", "or", "of", "the", "to", "for", "in", "on", "a", "an", "by", "at"}
def _title(h):
    h = h.strip(" .:-\u2013\u2014")
    if not h.isupper():
        return h
    ws = h.lower().split()
    return " ".join(w if (i and w in SMALL) else w.capitalize() for i, w in enumerate(ws))

def _boxes(lines, pages):
    """Merge consecutive lines of one clause into rectangles (one per page/column run)."""
    out, cur = [], None
    for l in lines:
        x0, y0, x1, y1 = l["bbox"]; pw = pages[l["page"] - 1]["width"]
        if cur and cur["page"] == l["page"] and y0 >= cur["bbox"][1] - 2 and abs(x0 - cur["x0_first"]) < 0.4 * pw:
            b = cur["bbox"]; cur["bbox"] = [min(b[0], x0), b[1], max(b[2], x1), max(b[3], y1)]
        else:
            if cur: out.append(cur)
            cur = {"page": l["page"], "bbox": [x0, y0, x1, y1], "x0_first": x0}
        
    if cur: out.append(cur)
    return [{"page": b["page"], "bbox": [round(v, 1) for v in b["bbox"]]} for b in out]

def _split_long(text):
    sents = re.split(r"(?<=[.;])\s+(?=[A-Z(])", text)
    parts, cur = [], []
    for s in sents:
        if cur and _words(" ".join(cur + [s])) > SPLIT_TO:
            parts.append(" ".join(cur)); cur = []
        cur.append(s)
    if cur: parts.append(" ".join(cur))
    return parts

def segment(extracted):
    pages = extracted["pages"]
    flat = [l for p in pages for l in p["lines"]]
    clauses, cur, pending = [], None, ""
    mode = "preamble"

    def flush():
        nonlocal cur
        if cur and cur["lines"]:
            cur["text"] = re.sub(r"\s+", " ", " ".join(l["text"] for l in cur["lines"])).strip()
            clauses.append(cur)
        cur = None

    def start(kind, heading, line):
        nonlocal cur
        flush(); cur = {"kind": kind, "heading": heading, "lines": [line]}

    prev = None
    for l in flat:
        t = l["text"]
        if WITNESS.match(t) and mode != "signature":
            flush(); mode = "signature"; cur = {"kind": "signature", "heading": "Signatures", "lines": [l]}; prev = l; continue
        if mode == "signature":
            cur["lines"].append(l); prev = l; continue
        if mode == "preamble" and not (SUB.match(t) or TOP.match(t)):
            # title and opening paragraph(s) before clause 1 stay together as the preamble
            if _heading_only(t, l) and not TOP.match(t) and not ART.match(t) and cur is None:
                start("preamble", "Preamble", l)
            elif cur is None:
                start("preamble", "Preamble", l)
            else:
                cur["lines"].append(l)
            prev = l; continue
        if _heading_only(t, l) and not LETTER.match(t):
            pending = _title(TOP.sub("", t, count=1) if TOP.match(t) else t)
            flush(); mode = "body"; prev = l; continue
        m = SUB.match(t) or TOP.match(t)
        if m:
            rem = t[m.end():]
            ih = INLINE_HEAD.match(rem)
            heading = _title(ih.group(1)) if ih and _words(ih.group(1)) <= 6 else pending
            if ih and _words(ih.group(1)) <= 6:
                pending = heading
            start("clause", heading, l); mode = "body"; prev = l; continue
        if LETTER.match(t) and cur and _words(" ".join(x["text"] for x in cur["lines"])) > 220:
            start("clause", cur["heading"], l); prev = l; continue
        if cur is None:
            kind = "preamble" if mode == "preamble" else "clause"
            start(kind, pending if kind == "clause" else "Preamble", l); prev = l; continue
        # paragraph break inside unnumbered text: big vertical gap after a finished sentence
        if prev and prev["page"] == l["page"] and cur["kind"] == "clause" and not LETTER.match(t):
            gap = l["bbox"][1] - prev["bbox"][3]; h = prev["bbox"][3] - prev["bbox"][1]
            done = prev["text"].rstrip().endswith((".", ";"))
            if gap > 0.8 * h and done and _words(" ".join(x["text"] for x in cur["lines"])) >= 25:
                start("clause", cur["heading"], l); prev = l; continue
        cur["lines"].append(l); prev = l
    flush()

    final, n, dropped = [], 0, 0
    for c in clauses:
        boxes = _boxes(c["lines"], pages)
        pages_touched = sorted({l["page"] for l in c["lines"]})
        parts = _split_long(c["text"]) if (c["kind"] == "clause" and _words(c["text"]) > MAX_WORDS) else [c["text"]]
        for i, txt in enumerate(parts):
            if c["kind"] == "clause" and _words(txt) < MIN_WORDS:
                dropped += 1; continue
            n += 1
            final.append({"clause_id": f"c{n:03d}", "kind": c["kind"], "heading": c["heading"], "text": txt,
                          "page": pages_touched[0], "boxes": boxes, "n_words": _words(txt),
                          "part": f"{i+1}/{len(parts)}" if len(parts) > 1 else ""})
    return final, dropped
