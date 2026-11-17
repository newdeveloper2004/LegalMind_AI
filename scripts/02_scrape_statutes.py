"""PakLex script 02 - statutory sections from the Pakistan Code.

Step 1  Build data/act_urls.json (Act name -> Pakistan Code page URL) from the
        alphabetical index, or fall back to the built-in priority list.
Step 2  For every Act: open its page, download the consolidated-law PDF,
        split it into sections and save one row per section.
Step 3  Classify every section by legal area and write the category CSVs.

Resumable: finished Acts are recorded in output/statutes/scraping_progress.csv
and their rows in output/statutes/_sections_raw.jsonl.

Usage:
  python scripts/02_scrape_statutes.py                       # all Acts, priority Acts first
  python scripts/02_scrape_statutes.py --priority-only       # only the 35 priority Acts
  python scripts/02_scrape_statutes.py --limit 5             # first 5 Acts (testing)
  python scripts/02_scrape_statutes.py --acts "Contract Act;Penal Code"
"""

import argparse
import json
import logging
import re
import string
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.classifier import AREA_KEYWORDS, LEGAL_AREAS, LegalClassifier          # noqa: E402
from utils.http_client import PoliteSession, setup_logging                        # noqa: E402
from utils.ocr_processor import OCRProcessor                                      # noqa: E402
from utils.pakistan_code_parser import amendments_from_footnotes, parse_pakistan_code_pdf  # noqa: E402
from utils.pdf_extractor import PDFExtractor                                      # noqa: E402
from utils.progress_tracker import ProgressTracker                                # noqa: E402
from utils.text_cleaner import LEGAL_KEYWORDS, TextCleaner                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "statutes"
LOG_DIR = ROOT / "output" / "logs"
ACT_URLS_FILE = ROOT / "data" / "act_urls.json"
RAW_FILE = OUT_DIR / "_sections_raw.jsonl"
PROGRESS_FILE = OUT_DIR / "scraping_progress.csv"

BASE = "https://www.pakistancode.gov.pk/english/"
INDEX_URL = BASE                                     # landing page (spec)
LETTER_URL = BASE + "LGu0xAD?alp={letter}&page=1&action=inactive"

COLUMNS = [
    "section_id", "act_name", "act_year", "section_number", "section_title", "section_text",
    "chapter", "legal_area", "subject_keywords", "related_sections", "source_url", "last_amended",
    "language", "is_active", "has_explanation", "has_exception", "word_count",
]

CATEGORY_FILES = {
    "contract_commercial.csv": ["Contract Law", "Corporate Law"],
    "criminal_law.csv": ["Criminal Law"],
    "civil_procedure.csv": ["Civil Procedure", "Evidence Law"],
    "property_tenancy.csv": ["Property Law", "Tenancy Law"],
    "labour_employment.csv": ["Employment Law"],
    "regulatory.csv": ["Tax Law", "Data Protection", "Consumer Law"],
    "family_law.csv": ["Family Law"],
    "other.csv": ["Other", "Constitutional Law"],
}

PRIORITY_ACTS = [
    "Contract Act 1872", "Pakistan Penal Code 1860", "Code of Civil Procedure 1908",
    "Code of Criminal Procedure 1898", "Transfer of Property Act 1882", "Specific Relief Act 1877",
    "Companies Act 2017", "West Pakistan Urban Rent Restriction Ordinance 1959",
    "Payment of Wages Act 1936", "Muslim Family Laws Ordinance 1961", "Income Tax Ordinance 2001",
    "Sales Tax Act 1990", "Limitation Act 1908", "Registration Act 1908", "Stamp Act 1899",
    "Sale of Goods Act 1930", "Partnership Act 1932", "Negotiable Instruments Act 1881",
    "Arbitration Act 1940", "Industrial Relations Act 2012", "Employees Old-Age Benefits Act 1976",
    "Factories Act 1934", "Workmen Compensation Act 1923", "Dissolution of Muslim Marriages Act 1939",
    "Guardian and Wards Act 1890", "West Pakistan Family Courts Act 1964",
    "Child Marriage Restraint Act 1929", "Qanun-e-Shahadat Order 1984", "Land Revenue Act 1967",
    "Consumer Protection Act 2019", "Prevention of Electronic Crimes Act 2016",
    "Anti-Terrorism Act 1997", "SECP Act 1997", "Personal Data Protection Act 2023",
    "Federal Excise Act 2005",
]

# Pakistan Code page URLs are opaque encoded IDs and cannot be constructed from
# an Act's name, so the fallback list carries URLs resolved from the live index
# (October 2026). Not on the federal Pakistan Code and therefore absent:
# West Pakistan Urban Rent Restriction Ordinance 1959 (provincial),
# Consumer Protection Act 2019 (no federal Act of that name),
# Personal Data Protection Act 2023 (not enacted).
PRIORITY_FALLBACK_URLS = {
    "Contract Act 1872": BASE + "UY2FqaJw1-apaUY2Fqa-a50%3D-sg-jjjjjjjjjjjjj",
    "Pakistan Penal Code 1860": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5lo-sg-jjjjjjjjjjjjj",
    "Code of Civil Procedure 1908": BASE + "UY2FqaJw1-apaUY2Fqa-apeb-sg-jjjjjjjjjjjjj",
    "Code of Criminal Procedure 1898": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5lp-sg-jjjjjjjjjjjjj",
    "Transfer of Property Act 1882": BASE + "UY2FqaJw1-apaUY2Fqa-bpk%3D-sg-jjjjjjjjjjjjj",
    "Specific Relief Act 1877": BASE + "UY2FqaJw1-apaUY2Fqa-bJ4%3D-sg-jjjjjjjjjjjjj",
    "Companies Act 2017": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5Zm-sg-jjjjjjjjjjjjj",
    "Payment of Wages Act 1936": BASE + "UY2FqaJw1-apaUY2Fqa-b56b-sg-jjjjjjjjjjjjj",
    "Muslim Family Laws Ordinance 1961": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5po-sg-jjjjjjjjjjjjj",
    "Income Tax Ordinance 2001": BASE + "UY2FqaJw1-apaUY2Fqa-a5acag%3D%3D-sg-jjjjjjjjjjjjj",
    "Sales Tax Act 1990": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2JxaJw%3D-sg-jjjjjjjjjjjjj",
    "Limitation Act 1908": BASE + "UY2FqaJw1-apaUY2Fqa-apab-sg-jjjjjjjjjjjjj",
    "Registration Act 1908": BASE + "UY2FqaJw1-apaUY2Fqa-apeU-sg-jjjjjjjjjjjjj",
    "Stamp Act 1899": BASE + "UY2FqaJw1-apaUY2Fqa-cpg%3D-sg-jjjjjjjjjjjjj",
    "Sale of Goods Act 1930": BASE + "UY2FqaJw1-apaUY2Fqa-a5aU-sg-jjjjjjjjjjjjj",
    "Partnership Act 1932": BASE + "UY2FqaJw1-apaUY2Fqa-a5ab-sg-jjjjjjjjjjjjj",
    "Negotiable Instruments Act 1881": BASE + "UY2FqaJw1-apaUY2Fqa-bpc%3D-sg-jjjjjjjjjjjjj",
    "Arbitration Act 1940": BASE + "UY2FqaJw1-apaUY2Fqa-cJab-sg-jjjjjjjjjjjjj",
    "Industrial Relations Act 2012": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2FqaZk%3D-sg-jjjjjjjjjjjjj",
    "Employees Old-Age Benefits Act 1976": BASE + "UY2FqaJw1-apaUY2Fqa-bpuUY2Rt-sg-jjjjjjjjjjjjj",
    "Factories Act 1934": BASE + "UY2FqaJw1-apaUY2Fqa-b56X-sg-jjjjjjjjjjjjj",
    "Workmen Compensation Act 1923": BASE + "UY2FqaJw1-apaUY2Fqa-ap2U-sg-jjjjjjjjjjjjj",
    "Dissolution of Muslim Marriages Act 1939": BASE + "UY2FqaJw1-apaUY2Fqa-cJaW-sg-jjjjjjjjjjjjj",
    "Guardian and Wards Act 1890": BASE + "UY2FqaJw1-apaUY2Fqa-cJc%3D-sg-jjjjjjjjjjjjj",
    "West Pakistan Family Courts Act 1964": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5lraQ%3D%3D-sg-jjjjjjjjjjjjj",
    "Child Marriage Restraint Act 1929": BASE + "UY2FqaJw1-apaUY2Fqa-ap%2Bb-sg-jjjjjjjjjjjjj",
    "Qanun-e-Shahadat Order 1984": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5plaw%3D%3D-sg-jjjjjjjjjjjjj",
    "Land Revenue Act 1967": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5tkaA%3D%3D-sg-jjjjjjjjjjjjj",
    "Prevention of Electronic Crimes Act 2016": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Jvbp8%3D-sg-jjjjjjjjjjjjj",
    "Anti-Terrorism Act 1997": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npappq-sg-jjjjjjjjjjjjj",
    "SECP Act 1997": BASE + "UY2FqaJw1-apaUY2Fqa-apqbYw%3D%3D-sg-jjjjjjjjjjjjj",
    "Federal Excise Act 2005": BASE + "UY2FqaJw1-apaUY2Fqa-apaUY2Npa5lrbg%3D%3D-sg-jjjjjjjjjjjjj",
}

# Words ignored when matching a priority name to an index entry
_MATCH_STOP = {"the", "of", "and", "act", "ordinance", "order", "code", "west", "pakistan", "federal"}
# Priority names that Pakistan Code lists under a different title
PRIORITY_ALIASES = {
    "SECP Act 1997": "Securities and Exchange Commission of Pakistan Act 1997",
}

# Keyword vocabulary for statutes: the judgment vocabulary plus every legal-area term
STATUTE_VOCABULARY = sorted(
    {k for kws in LEGAL_KEYWORDS.values() for k in kws}
    | {k for kws in AREA_KEYWORDS.values() for k in kws}
    | {"qatl", "qisas", "diyat", "ta'zir", "punished", "imprisonment", "fine", "death", "hurt",
       "court", "magistrate", "police", "warrant", "summons", "suit", "decree", "appeal"})

log = logging.getLogger("paklex.statutes")


def normalize_act_name(raw):
    """'Code of Civil Procedure (CPC) , 1908 (Under Review)' -> 'Code of Civil Procedure 1908'."""
    name = " ".join(raw.replace("\xa0", " ").split())
    repealed = bool(re.search(r"\brepeal", name, re.I))

    def drop(m):
        inner = m.group(1)
        if re.search(r"repeal|review|amend|act no|ord\.|of \d{4}|^\s*[IVXLC]+\s*$|^[A-Z.]{2,8}$|w\.e\.f|"
                     r"website|dated|same as|extracted", inner, re.I):
            return " "
        return m.group(0)

    name = re.sub(r"\(([^()]*)\)", drop, name)
    if name.count(")") > name.count("("):          # stray ")" in a few index entries
        name = name.replace(")", "")
    name = re.sub(r"\s*,\s*", " ", name)
    name = " ".join(name.split()).strip(" ,.-")
    return name + (" (Repealed)" if repealed else "")


def compact_id(name):
    return re.sub(r"[^A-Za-z0-9]", "", re.sub(r"\(Repealed\)", "", name))


def _year(name):
    m = re.search(r"(1[789]\d{2}|20\d{2})", name)
    return int(m.group(1)) if m else None


def _match_tokens(name):
    words = re.findall(r"[a-z]+", name.lower().replace("-", " "))
    # crude plural stemming so "Guardian and Wards" matches "Guardians and Wards"
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w
            for w in words if w not in _MATCH_STOP and len(w) > 1}


def match_priority(priority_name, act_urls):
    """Find the index entry for a priority Act (same year, best token overlap)."""
    priority_name = PRIORITY_ALIASES.get(priority_name, priority_name)
    if priority_name in act_urls:
        return priority_name
    year = _year(priority_name)
    want = _match_tokens(priority_name)
    best, best_score = None, 0.0
    for name in act_urls:
        if "(Repealed)" in name or _year(name) != year:
            continue
        have = _match_tokens(name)
        if not have or not want:
            continue
        score = len(want & have) / len(want | have)
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= 0.5 else None


def related_sections(text, own_number):
    refs = []
    for m in re.finditer(r"\b[Ss]ections?\s+((?:\d+[A-Z]*(?:\s*\(\w{1,4}\))*\s*(?:,|and|or|to)?\s*)+)", text):
        for num in re.findall(r"(?<![(\w])(\d{1,3}[A-Z]*)\b", m.group(1)):
            if num != own_number:
                refs.append("s" + num)
    return ",".join(dict.fromkeys(refs))


class StatuteScraper:
    def __init__(self, client=None):
        self.client = client or PoliteSession()
        self.pdf = PDFExtractor()
        self.cleaner = TextCleaner()
        self.classifier = LegalClassifier()
        self._ocr = None
        self.progress = ProgressTracker(str(PROGRESS_FILE))
        self.failed = {}

    # ------------------------------------------------------- Step 1: URLs
    def scrape_index(self):
        act_urls = {}
        landing = self.client.get(INDEX_URL, timeout=60)
        letters = string.ascii_uppercase
        if landing is not None:
            found = re.findall(r"LGu0xAD\?alp=([A-Z])&", landing.text)
            letters = sorted(set(found)) or letters
        for letter in tqdm(letters, desc="Pakistan Code index"):
            resp = self.client.get(LETTER_URL.format(letter=letter), timeout=60)
            if resp is None:
                continue
            soup = BeautifulSoup(resp.content, "lxml")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "-sg-jjjjjjjjjjjjj" not in href:
                    continue
                name = normalize_act_name(a.get_text(" ", strip=True))
                if name and _year(name):
                    act_urls.setdefault(name, BASE + href.lstrip("/"))
        return act_urls

    def get_act_urls(self, refresh=False):
        if ACT_URLS_FILE.exists() and not refresh:
            with open(ACT_URLS_FILE, encoding="utf-8") as fh:
                act_urls = json.load(fh)
            print(f"Loaded {len(act_urls)} Act URLs from {ACT_URLS_FILE.relative_to(ROOT)}")
            return act_urls
        act_urls = {}
        try:
            act_urls = self.scrape_index()
        except Exception:
            log.exception("Pakistan Code index scrape failed")
        if len(act_urls) < 50:
            log.warning("Index scrape returned %d Acts; using the built-in priority list", len(act_urls))
            act_urls = dict(PRIORITY_FALLBACK_URLS)
        ACT_URLS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(ACT_URLS_FILE, "w", encoding="utf-8") as fh:
            json.dump(dict(sorted(act_urls.items())), fh, indent=2, ensure_ascii=False)
        print(f"Saved {len(act_urls)} Act URLs to {ACT_URLS_FILE.relative_to(ROOT)}")
        return act_urls

    def build_queue(self, act_urls, priority_only=False, name_filters=None):
        """Priority Acts first (in spec order), then everything else alphabetically."""
        queue, seen = [], set()
        missing = []
        for pname in PRIORITY_ACTS:
            match = pname if pname in act_urls else match_priority(pname, act_urls)
            if match and match not in seen:
                queue.append((match, act_urls[match]))
                seen.add(match)
            elif not match:
                missing.append(pname)
        if missing:
            log.warning("Priority Acts not found on Pakistan Code: %s", "; ".join(missing))
            for name in missing:
                self.failed[name] = "not listed on Pakistan Code (federal) index"
        if not priority_only:
            queue.extend((n, u) for n, u in sorted(act_urls.items()) if n not in seen)
        if name_filters:
            filters = [f.lower() for f in name_filters]
            queue = [(n, u) for n, u in queue if any(f in n.lower() for f in filters)]
        return queue

    # ------------------------------------------------------ Step 2: Acts
    @property
    def ocr(self):
        if self._ocr is None:
            self._ocr = OCRProcessor()
        return self._ocr

    def _pdf_url(self, page_url):
        resp = self.client.get(page_url, timeout=60)
        if resp is None:
            return None
        m = re.search(r"https?://(?:www\.)?pakistancode\.gov\.pk/pdffiles/[^\"'#\s]+\.pdf", resp.text)
        return m.group(0) if m else None

    def _page_texts(self, pdf_bytes, act_name):
        pages = self.pdf.extract_pages_from_bytes(pdf_bytes)
        joined = " ".join(pages)
        # Pakistan Code replaces the text of many repealed laws with a one-line notice
        if len(joined.split()) < 30 and "LAW HAS BEEN REPEALED" in joined.upper():
            raise RuntimeError("repealed: Pakistan Code publishes only a 'law has been repealed' notice")
        if not self.pdf.is_scanned(joined):
            return pages, False
        if not self.ocr.available:
            raise RuntimeError("scanned PDF and OCR is unavailable")
        logging.getLogger("paklex.ocr").info("OCR used for statute: %s", act_name)
        images = self.pdf.get_page_images(pdf_bytes)
        return [self.ocr.ocr_image(img) for img in images], True

    def scrape_act(self, act_name, page_url):
        pdf_url = self._pdf_url(page_url)
        if not pdf_url:
            raise RuntimeError("no PDF link on Act page")
        pdf_bytes = self.pdf.download_pdf(pdf_url, self.client, timeout=120)
        if not pdf_bytes:
            raise RuntimeError("PDF download failed")
        pages, _ = self._page_texts(pdf_bytes, act_name)
        units = parse_pakistan_code_pdf(pages)
        if not units:
            raise RuntimeError("no sections recognised in PDF")
        return self.build_records(act_name, pdf_url, units)

    def build_records(self, act_name, source_url, units):
        act_repealed = "(Repealed)" in act_name
        clean_name = act_name.replace(" (Repealed)", "")
        act_id = compact_id(clean_name)
        override_area = self.classifier.area_for_act(clean_name)
        records, used_ids = [], Counter()
        for u in units:
            text = u.text
            number = u.number
            suffix = f"s{number}" if u.kind == "section" and number[:1].isdigit() else re.sub(r"[^\w-]", "", number)
            sid = f"{act_id}-{suffix}"
            used_ids[sid] += 1
            if used_ids[sid] > 1:
                sid = f"{sid}-{used_ids[sid]}"
            if u.chapter:
                chapter = f"Chapter {u.chapter}" + (f" - {u.chapter_title}" if u.chapter_title else "")
                if u.chapter.startswith("Order"):
                    chapter = u.chapter + (f" - {u.chapter_title}" if u.chapter_title else "")
            elif u.part:
                chapter = f"Part {u.part}" + (f" - {u.part_title}" if u.part_title else "")
            else:
                chapter = ""
            amend_years = [y for _, y in amendments_from_footnotes(u.footnotes) if y]
            title_l = u.title.lower()
            inactive = (act_repealed or title_l in ("omitted", "repealed")
                        or bool(re.match(r"^\[?\s*(omitted|repealed|rep\.)", text.strip(), re.I)))
            records.append({
                "section_id": sid,
                "act_name": clean_name,
                "act_year": _year(clean_name),
                "section_number": number,
                "section_title": u.title,
                "section_text": text,
                "chapter": chapter,
                "legal_area": override_area or self.classifier.classify_legal_area(text, title=clean_name),
                "subject_keywords": ",".join(self.cleaner.extract_keywords(
                    f"{u.title} {text}", vocabulary=STATUTE_VOCABULARY)),
                "related_sections": related_sections(text, number),
                "source_url": source_url,
                "last_amended": max(amend_years) if amend_years else None,
                "language": self.cleaner.detect_language(text),
                "is_active": not inactive,
                "has_explanation": bool(re.search(r"\bExplanation\b", text)),
                "has_exception": bool(re.search(r"\bException\b", text)),
                "word_count": len(text.split()),
            })
        return records

    def run(self, queue):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for act_name, page_url in tqdm(queue, desc="Acts"):
            if self.progress.is_completed(page_url):
                continue
            try:
                records = self.scrape_act(act_name, page_url)
                with open(RAW_FILE, "a", encoding="utf-8") as fh:
                    for rec in records:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.progress.mark_completed(page_url, "success")
                tqdm.write(f"  {act_name}: {len(records)} sections")
            except Exception as exc:
                if str(exc).startswith("repealed:"):     # nothing to extract - don't retry
                    log.info("Skipped %s: %s", act_name, exc)
                    self.progress.mark_completed(page_url, "skipped", error=exc)
                    continue
                log.error("Act failed: %s (%s): %s", act_name, page_url, exc)
                self.failed[act_name] = str(exc)
                self.progress.mark_completed(page_url, "failed", error=exc)
        self.progress.save_progress()

    # ------------------------------------------------- Step 3: categorise
    @staticmethod
    def load_raw():
        if not RAW_FILE.exists():
            return pd.DataFrame(columns=COLUMNS)
        rows = [json.loads(line) for line in open(RAW_FILE, encoding="utf-8") if line.strip()]
        df = pd.DataFrame(rows, columns=COLUMNS)
        return df.drop_duplicates(subset="section_id", keep="last").reset_index(drop=True)

    def save_categories(self, df):
        df = df.copy()
        df["act_year"] = df["act_year"].astype("Int64")
        df["last_amended"] = pd.to_numeric(df["last_amended"], errors="coerce").astype("Int64")
        for filename, areas in CATEGORY_FILES.items():
            df[df["legal_area"].isin(areas)].to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")
        df.to_csv(OUT_DIR / "all_statutes.csv", index=False, encoding="utf-8-sig")

    def print_stats(self, df):
        print("\n" + "=" * 60)
        print("STATUTE EXTRACTION COMPLETE")
        print("=" * 60)
        print(f"Total sections collected: {len(df)}")
        print(f"Acts covered:             {df['act_name'].nunique()}")
        print("\nPer Act section counts:")
        for act, n in df["act_name"].value_counts().items():
            print(f"  {act:<60} {n:>5}")
        print("\nPer legal area:")
        for area in LEGAL_AREAS:
            n = int((df["legal_area"] == area).sum())
            if n:
                print(f"  {area:<20} {n:>6}")
        if self.failed:
            print("\nActs that failed (retry manually):")
            for act, reason in self.failed.items():
                print(f"  - {act}: {reason}")
            failed_file = LOG_DIR / "failed_acts.txt"
            with open(failed_file, "w", encoding="utf-8") as fh:
                for act, reason in self.failed.items():
                    fh.write(f"{act}\t{reason}\n")
            print(f"(also written to {failed_file.relative_to(ROOT)})")


def main():
    parser = argparse.ArgumentParser(description="Scrape statutory sections from Pakistan Code")
    parser.add_argument("--limit", type=int, help="process only the first N Acts of the queue")
    parser.add_argument("--priority-only", action="store_true", help="only the 35 priority Acts")
    parser.add_argument("--acts", help="semicolon-separated name filters, e.g. 'Contract Act;Penal Code'")
    parser.add_argument("--refresh-index", action="store_true", help="re-scrape data/act_urls.json")
    args = parser.parse_args()

    setup_logging(str(LOG_DIR))
    print("=" * 60)
    print("PakLex - Statutory sections (Pakistan Code)")
    print("=" * 60)
    scraper = StatuteScraper()
    try:
        act_urls = scraper.get_act_urls(refresh=args.refresh_index)
        filters = [f.strip() for f in args.acts.split(";")] if args.acts else None
        queue = scraper.build_queue(act_urls, priority_only=args.priority_only, name_filters=filters)
        if args.limit:
            queue = queue[:args.limit]
        print(f"Acts queued: {len(queue)}")
        scraper.run(queue)
        df = scraper.load_raw()
        scraper.save_categories(df)
        scraper.print_stats(df)
    finally:
        scraper.client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
