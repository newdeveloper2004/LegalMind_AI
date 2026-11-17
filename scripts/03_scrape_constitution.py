"""PakLex script 03 - Constitution of the Islamic Republic of Pakistan, 1973.

Sources (in the order required by the project spec):
  1. Constitute Project structured JSON (Pakistan_2018.json)
  2. Pakistan Code consolidated PDF (fallback)

Outputs:
  output/constitution/constitution_articles.csv
  output/constitution/constitution_schedules.csv

Usage:
  python scripts/03_scrape_constitution.py                 # spec order
  python scripts/03_scrape_constitution.py --source pakistancode
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.http_client import PoliteSession, setup_logging          # noqa: E402
from utils.pakistan_code_parser import (                            # noqa: E402
    amendments_from_footnotes, constitutional_amendments, parse_pakistan_code_pdf)
from utils.pdf_extractor import PDFExtractor                        # noqa: E402
from utils.text_cleaner import TextCleaner                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "constitution"
LOG_DIR = ROOT / "output" / "logs"

CONSTITUTE_URL = "https://constituteproject.org/constitution/Pakistan_2018.json"
# The URL given in the spec (".../UY2NFdFwhite-apafs9qpafs=") returns 404; this
# is the Constitution's current page on Pakistan Code, which embeds the PDF.
PAKCODE_PAGE_URL = "https://www.pakistancode.gov.pk/english/UY2FqaJw1-apaUY2Fqa-apaUY2Fvbpw%3D-sg-jjjjjjjjjjjjj"
PAKCODE_INDEX_URL = "https://www.pakistancode.gov.pk/english/"

ARTICLE_COLUMNS = [
    "article_id", "article_number", "article_title", "article_text", "part_number", "part_title",
    "chapter_number", "chapter_title", "amendment_number", "amendment_year", "is_fundamental_right",
    "is_directive_principle", "related_articles", "subject_keywords", "has_been_amended",
    "word_count", "source_url",
]
SCHEDULE_COLUMNS = ["schedule_id", "schedule_number", "schedule_title", "schedule_text",
                    "related_article", "word_count"]

# Actual Part structure of the 1973 Constitution, used only when the source
# does not state the Part of an Article.
PART_RANGES = [
    ("I", "Introductory", 1, 6),
    ("II", "Fundamental Rights and Principles of Policy", 7, 40),
    ("III", "The Federation of Pakistan", 41, 100),
    ("IV", "Provinces", 101, 140),
    ("V", "Relations between Federation and Provinces", 141, 159),
    ("VI", "Finance, Property, Contracts and Suits", 160, 174),
    ("VII", "The Judicature", 175, 212),
    ("VIII", "Elections", 213, 226),
    ("IX", "Islamic Provisions", 227, 231),
    ("X", "Emergency Provisions", 232, 237),
    ("XI", "Amendment of Constitution", 238, 239),
    ("XII", "Miscellaneous", 240, 280),
]

CONSTITUTION_KEYWORDS = [
    "fundamental rights", "citizen", "liberty", "equality", "property", "religion", "freedom",
    "president", "prime minister", "parliament", "majlis-e-shoora", "national assembly", "senate",
    "province", "provincial assembly", "governor", "federation", "federal government",
    "supreme court", "high court", "federal constitutional court", "judge", "judicial commission",
    "election", "election commission", "finance", "tax", "revenue", "emergency", "islam",
    "council of common interests", "armed forces", "local government", "amendment", "oath",
    "service of pakistan", "public order", "law", "court",
]
_KW_RX = {k: re.compile(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])") for k in CONSTITUTION_KEYWORDS}
_ARABIC = re.compile(r"[؀-ۿ]")
ORDINALS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth"]

log = logging.getLogger("paklex.constitution")


def _int_part(number):
    m = re.match(r"(\d+)", str(number))
    return int(m.group(1)) if m else None


def _keywords(text, n=8):
    low = text.lower()
    counts = {k: len(rx.findall(low)) for k, rx in _KW_RX.items()}
    return [k for k, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c][:n]


def _related_articles(text, own_number):
    refs = re.findall(r"\bArticles?\s+((?:\d+[A-Z]*(?:\s*\([^)]{1,6}\))*\s*(?:,|and|or|to)?\s*)+)", text)
    found = []
    for group in refs:
        for num in re.findall(r"(?<![(\d])(\d{1,3}[A-Z]*)\b", group):
            if num != own_number and _int_part(num) and _int_part(num) <= 280:
                found.append(num)
    return ",".join(dict.fromkeys(found))


def _fallback_part(number):
    n = _int_part(number)
    if n is None:
        return "", ""
    for roman, title, lo, hi in PART_RANGES:
        if lo <= n <= hi:
            return roman, title
    return "", ""


class ConstitutionScraper:
    def __init__(self, client=None):
        self.client = client or PoliteSession()
        self.pdf = PDFExtractor()
        self.cleaner = TextCleaner()
        self.articles = []
        self.schedules = []
        self.source_url = ""
        self.source_name = ""

    # ------------------------------------------------------------- records
    def _article_record(self, number, title, text, part="", part_title="", chapter="", chapter_title="",
                        footnotes=()):
        n = _int_part(number)
        if not part:
            part, part_title = _fallback_part(number)
        amendments = constitutional_amendments(footnotes)
        other = amendments_from_footnotes(footnotes)
        if amendments:
            amendment_number, amendment_year = amendments[-1]
        elif other:
            law, amendment_year = max(other, key=lambda x: x[1])
            amendment_number = law
        else:
            amendment_number, amendment_year = "", None
        is_omitted = title.strip().lower() in ("omitted", "repealed")
        number_id = "PREAMBLE" if number == "Preamble" else f"A{number}"
        return {
            "article_id": f"CONST-1973-{number_id}",
            "article_number": number,
            "article_title": title,
            "article_text": text,
            "part_number": part,
            "part_title": part_title,
            "chapter_number": chapter,
            "chapter_title": chapter_title,
            "amendment_number": amendment_number,
            "amendment_year": amendment_year,
            "is_fundamental_right": n is not None and 8 <= n <= 28,
            "is_directive_principle": n is not None and 29 <= n <= 40,
            "related_articles": _related_articles(text, number),
            "subject_keywords": ",".join(_keywords(f"{title} {text}")),
            "has_been_amended": bool(footnotes) or is_omitted,
            "word_count": len(text.split()),
            "source_url": self.source_url,
        }

    def _schedule_record(self, number, title, text, related=""):
        if number == "Annex":
            sid = "CONST-1973-ANNEX"
        else:
            ordinal = number.split()[0]
            sid = f"CONST-1973-SCH{ORDINALS.index(ordinal) + 1}" if ordinal in ORDINALS else "CONST-1973-SCH"
        if not related:
            m = re.search(r"\[?\(?((?:Article|Articles)\s+\d+[A-Z]*(?:\s*\([^)]*\))*)", f"{title} {text[:200]}")
            related = m.group(1) if m else ""
        return {
            "schedule_id": sid,
            "schedule_number": number,
            "schedule_title": title,
            "schedule_text": text,
            "related_article": related,
            "word_count": len(text.split()),
        }

    # -------------------------------------------------- Constitute Project
    @staticmethod
    def _english(content):
        """Pick the English string from Constitute's bilingual content list."""
        items = []
        for c in content or []:
            if isinstance(c, dict):
                c = c.get("text") or c.get("content") or ""
            if isinstance(c, str) and c.strip():
                items.append(c.strip())
        if not items:
            return ""
        return min(items, key=lambda s: len(_ARABIC.findall(s)) / max(len(s), 1))

    @staticmethod
    def _children(nodes):
        """Constitute nests sections as dicts, and sometimes as lists of dicts."""
        if isinstance(nodes, dict):
            yield nodes
        elif isinstance(nodes, list):
            for n in nodes:
                yield from ConstitutionScraper._children(n)

    def _collect_text(self, node, depth=0):
        lines = []
        for child in self._children(node.get("section")):
            text = self._english(child.get("content"))
            if text:
                lines.append(("  " * depth) + text)
            lines.extend(self._collect_text(child, depth + 1))
        return lines

    def scrape_constitute(self):
        resp = self.client.get(CONSTITUTE_URL, timeout=60)
        if resp is None:
            return False
        try:
            doc = resp.json()["document"]
        except Exception as exc:
            log.error("Constitute JSON could not be parsed: %s", exc)
            return False
        self.source_url, self.source_name = CONSTITUTE_URL, "Constitute Project (2018 text)"

        def walk(nodes, part="", part_title="", chapter="", chapter_title=""):
            for node in self._children(nodes):
                heading = self._english(node.get("content"))
                m_part = re.match(r"^PART\s+([IVXLC]+)\.\s*(.*)", heading)
                m_chap = re.match(r"^CHAPTER\s+(\d+[A-Z]?)\.\s*(.*)", heading)
                m_art = re.match(r"^(\d{1,3}[A-Z]{0,3})\.\s*(.*)", heading)
                m_sch = re.match(r"^(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH)\s+SCHEDULE\.?\s*(.*)", heading)
                if m_part:
                    walk(node.get("section"), m_part.group(1), m_part.group(2).strip(), "", "")
                elif m_chap:
                    walk(node.get("section"), part, part_title, m_chap.group(1), m_chap.group(2).strip().title())
                elif m_sch or heading.upper().startswith("ANNEX"):
                    if m_sch:
                        number, title = f"{m_sch.group(1).title()} Schedule", m_sch.group(2).strip()
                    else:
                        number, title = "Annex", re.sub(r"^ANNEX\.?\s*", "", heading)
                    text = "\n".join(self._collect_text(node))
                    self.schedules.append(self._schedule_record(number, title, text))
                elif heading.lower().startswith("preamble"):
                    text = "\n".join(self._collect_text(node))
                    self.articles.append(self._article_record("Preamble", "Preamble", text))
                elif m_art:
                    text = "\n".join(self._collect_text(node))
                    self.articles.append(self._article_record(
                        m_art.group(1), m_art.group(2).strip(), text, part, part_title, chapter, chapter_title))
                else:
                    walk(node.get("section"), part, part_title, chapter, chapter_title)

        try:
            walk(doc.get("section"))
        except Exception:
            log.exception("Unexpected Constitute JSON structure")
            self.articles, self.schedules = [], []
            return False
        if len(self.articles) < 200:
            log.error("Constitute JSON yielded only %d articles - treating as failed", len(self.articles))
            self.articles, self.schedules = [], []
            return False
        log.warning("Using Constitute Project text: this is the 2018 consolidation and does not include "
                    "later amendments (e.g. 26th Amendment 2024, 27th Amendment 2025), and it carries no "
                    "amendment footnotes. Use --source pakistancode for the current text.")
        return True

    # ------------------------------------------------------- Pakistan Code
    def _find_pdf_url(self):
        for page_url in (PAKCODE_PAGE_URL, PAKCODE_INDEX_URL):
            resp = self.client.get(page_url, timeout=60)
            if resp is None:
                continue
            m = re.search(r"https?://(?:www\.)?pakistancode\.gov\.pk/pdffiles/[^\"'#\s]+\.pdf", resp.text)
            if m:
                return m.group(0)
        return None

    def scrape_pakistan_code(self):
        pdf_url = self._find_pdf_url()
        if not pdf_url:
            log.error("Could not locate the Constitution PDF on Pakistan Code")
            return False
        pdf_bytes = self.pdf.download_pdf(pdf_url, self.client, timeout=120)
        if not pdf_bytes:
            return False
        self.source_url, self.source_name = pdf_url, "Pakistan Code (current consolidated PDF)"
        units = parse_pakistan_code_pdf(self.pdf.extract_pages_from_bytes(pdf_bytes))
        for u in units:
            text = u.text
            if u.kind == "schedule":
                title, related = u.title, u.related
                ref = re.fullmatch(r"\(?((?:Article|Articles)\s+[^)]+)\)?", title)
                if ref:                               # "ANNEX (Article 2A)"
                    related, title = ref.group(1), ""
                if not title and u.number == "Annex":
                    title = "The Objectives Resolution" if "Objectives Resolution" in text[:200] else ""
                self.schedules.append(self._schedule_record(u.number, title.strip(" [").title()
                                                            if title.isupper() else title.strip(" ["),
                                                            text, related))
            else:
                self.articles.append(self._article_record(
                    u.number, u.title, text, u.part, u.part_title, u.chapter, u.chapter_title, u.footnotes))
        if len(self.articles) < 200:
            log.error("Pakistan Code PDF yielded only %d articles", len(self.articles))
            return False
        return True

    # --------------------------------------------------------------- run
    def run(self, source="auto"):
        order = {"auto": ["constitute", "pakistancode"],
                 "constitute": ["constitute"],
                 "pakistancode": ["pakistancode"]}[source]
        for name in order:
            self.articles, self.schedules = [], []
            ok = self.scrape_constitute() if name == "constitute" else self.scrape_pakistan_code()
            if ok:
                return True
            log.warning("Source '%s' failed%s", name, ", trying fallback" if name != order[-1] else "")
        return False

    def save(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        articles = pd.DataFrame(self.articles, columns=ARTICLE_COLUMNS)
        articles["amendment_year"] = articles["amendment_year"].astype("Int64")
        articles.to_csv(OUT_DIR / "constitution_articles.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(self.schedules, columns=SCHEDULE_COLUMNS).to_csv(
            OUT_DIR / "constitution_schedules.csv", index=False, encoding="utf-8-sig")

    def print_stats(self):
        numbered = [a for a in self.articles if a["article_number"] != "Preamble"]
        print("\n" + "=" * 60)
        print("CONSTITUTION EXTRACTION COMPLETE")
        print("=" * 60)
        print(f"Source:                    {self.source_name}")
        print(f"Total Articles extracted:  {len(numbered)} (+ Preamble)" if len(numbered) != len(self.articles)
              else f"Total Articles extracted:  {len(numbered)}")
        print(f"Total Schedules extracted: {len(self.schedules)}")
        print(f"Fundamental Rights count:  {sum(a['is_fundamental_right'] for a in numbered)}")
        print(f"Directive Principles count:{sum(a['is_directive_principle'] for a in numbered):>3}")
        print(f"Articles marked as amended:{sum(a['has_been_amended'] for a in numbered):>4}")
        ints = {_int_part(a["article_number"]) for a in numbered}
        missing = [n for n in range(1, 281) if n not in ints]
        print(f"Missing Article numbers:   {missing if missing else 'none'}")


def main():
    parser = argparse.ArgumentParser(description="Scrape the Constitution of Pakistan for PakLex")
    parser.add_argument("--source", choices=["auto", "constitute", "pakistancode"], default="auto",
                        help="auto = Constitute Project first, Pakistan Code as fallback (spec order)")
    args = parser.parse_args()

    setup_logging(str(LOG_DIR))
    print("=" * 60)
    print("PakLex - Constitution of Pakistan 1973")
    print("=" * 60)
    scraper = ConstitutionScraper()
    try:
        if not scraper.run(args.source):
            log.error("All Constitution sources failed; nothing written")
            return 1
        scraper.save()
        scraper.print_stats()
        print(f"\nSaved: {OUT_DIR / 'constitution_articles.csv'}")
        print(f"Saved: {OUT_DIR / 'constitution_schedules.csv'}")
    finally:
        scraper.client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
