"""Stage 1a: read a text-based PDF into positioned lines (page, bbox, text), minus headers/footers/page numbers."""
import re, math, collections
try:
    import pymupdf as fitz
except ImportError:
    import fitz

PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?\s*$", re.I)

def _norm(t):
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", t.lower())).strip()

def _in_margin(line, page):
    y0, y1 = line["bbox"][1], line["bbox"][3]
    return y0 < 0.10 * page["height"] or y1 > 0.90 * page["height"]

def extract_lines(path):
    """Returns {'pages': [...], 'scanned': bool, 'removed': int}. Coordinates are PDF points, origin top-left."""
    doc = fitz.open(path)
    pages, total_chars = [], 0
    for pno, page in enumerate(doc, 1):
        d = page.get_text("dict", sort=True)
        lines = []
        for bi, b in enumerate(d["blocks"]):
            if b.get("type") != 0:
                continue
            for ln in b["lines"]:
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = re.sub(
                    r"\s+",
                    " ",
                    "".join(s["text"] for s in ln["spans"]).replace("\u00ad", "-"),
                ).strip()
                if not text:
                    continue
                total_chars += len(text)
                bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                lines.append({"page": pno, "bbox": [round(v, 1) for v in ln["bbox"]], "text": text,
                              "block": bi, "size": round(max(s["size"] for s in spans), 1), "bold": bool(bold)})
        pages.append({"page": pno, "width": round(page.rect.width, 1), "height": round(page.rect.height, 1), "lines": lines})
    n = len(pages)
    scanned = n == 0 or total_chars / n < 200          # almost no text layer -> needs OCR (out of scope)
    # drop headers/footers: margin lines that repeat on most pages, and bare page numbers
    cnt = collections.Counter()
    for p in pages:
        cnt.update({_norm(l["text"]) for l in p["lines"] if _in_margin(l, p)})
    removed = 0
    for p in pages:
        keep = []
        for l in p["lines"]:
            m = _in_margin(l, p)
            repeated = m and n >= 2 and cnt[_norm(l["text"])] >= max(2, math.ceil(0.6 * n))
            if repeated or (m and PAGE_NUM.match(l["text"])):
                removed += 1
                continue
            keep.append(l)
        p["lines"] = keep
    return {"pages": pages, "scanned": scanned, "removed": removed}
