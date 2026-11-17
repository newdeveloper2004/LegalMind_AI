"""PakLex script 01 - court judgments from public Pakistani court portals.

Courts and sources:
  SCP  Supreme Court of Pakistan   CommonLII  (/pk/cases/PKSC/{year}/)
                                   or a local folder of downloaded judgments (--scp-local-dir)
  LHC  Lahore High Court           data.lhc.gov.pk reported-judgments listing (+ per-year results)
  SHC  Sindh High Court            caselaw.shc.gov.pk public case-law listing
  IHC  Islamabad High Court        mis.ihc.gov.pk public judgments service

Every judgment PDF is downloaded, text-extracted with PyMuPDF (OCR with
PaddleOCR when the PDF is scanned), cleaned, annotated with rule-based
fields and appended to output/court_judgments/{court}_judgments.jsonl.

Resumable: processed URLs are kept in output/court_judgments/scraping_progress.csv.

Usage:
  python scripts/01_scrape_court_judgments.py                         # all courts, 2015-2024
  python scripts/01_scrape_court_judgments.py --courts scp --years 2023 --limit 20
  python scripts/01_scrape_court_judgments.py --courts lhc,ihc --years 2022-2024
  python scripts/01_scrape_court_judgments.py --courts scp --scp-local-dir D:/scp_pdfs
"""

import argparse
import base64
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote_plus, urljoin, urlparse

from bs4 import BeautifulSoup
from requests.utils import requote_uri
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.classifier import LegalClassifier                     # noqa: E402
from utils.http_client import PoliteSession, setup_logging       # noqa: E402
from utils.ocr_processor import OCRProcessor                     # noqa: E402
from utils.pdf_extractor import PDFExtractor                     # noqa: E402
from utils.progress_tracker import ProgressTracker               # noqa: E402
from utils.text_cleaner import TextCleaner, normalize_date       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "court_judgments"
LOG_DIR = ROOT / "output" / "logs"
PROGRESS_FILE = OUT_DIR / "scraping_progress.csv"

COURTS = {
    "scp": ("SCP", "Supreme Court of Pakistan", "scp_judgments.jsonl"),
    "lhc": ("LHC", "Lahore High Court", "lhc_judgments.jsonl"),
    "shc": ("SHC", "Sindh High Court", "shc_judgments.jsonl"),
    "ihc": ("IHC", "Islamabad High Court", "ihc_judgments.jsonl"),
}

SCP_YEAR_URL = "https://www.commonlii.org/pk/cases/PKSC/{year}/"
# Open (MIT) corpus of ~1,400 full-text Supreme Court judgments, text extracted from the
# official supremecourt.gov.pk PDFs. Used when CommonLII refuses automated access.
SCP_HF_DATASET = "Ibtehaj10/supreme-court-of-pak-judgments"
SCP_HF_PARQUET = ("https://huggingface.co/datasets/Ibtehaj10/supreme-court-of-pak-judgments/"
                  "resolve/main/data/train-00000-of-00001.parquet")
SCP_HF_CACHE = ROOT / "data" / "scp_hf_judgments.parquet"
LHC_LISTING_URL = "https://data.lhc.gov.pk/reported_judgments/judgments_approved_for_reporting"
# The listing page loads its year search from this endpoint (see the page's own JavaScript).
LHC_RESULTS_URL = "https://data.lhc.gov.pk/dynamic/approved_judgments_result_new.php"
SHC_BASE = "https://caselaw.shc.gov.pk/caselaw/"
SHC_LISTING_URLS = [SHC_BASE + "public/home", SHC_BASE + "public/top-trend-judgements"]
# https://ihc.gov.pk/judgments (spec) returns 404; IHC judgments are served by mis.ihc.gov.pk.
IHC_BASE = "https://mis.ihc.gov.pk"
IHC_LATEST_URL = IHC_BASE + "/ihc.asmx/GetLatestJgmntsNew"
IHC_SEARCH_URL = IHC_BASE + "/ihc.asmx/srchDecisionClms"

RECORD_FIELDS = [
    "judgment_id", "court", "citation", "case_title", "year", "date_decided", "judges", "case_type",
    "legal_area", "statutes_cited", "precedents_cited", "petitioner_arguments", "respondent_arguments",
    "court_analysis", "verdict", "remedy_granted", "full_text", "source_url", "word_count", "language",
    "reported_in", "is_scanned_pdf", "subject_keywords",
]

REPORTER_RE = re.compile(r"\b(PLD|SCMR|MLD|PTD|CLC|CLD|YLR|PLC|PCr\.?\s?LJ|LHC|SHC|IHC|PHC|BHC)\b")

log = logging.getLogger("paklex.judgments")


def normalize_parties(title):
    title = " ".join((title or "").split())
    title = re.sub(r"\s*-\s*(?:VS|Vs|vs|V/S)\.?\s*-\s*", " v ", title)     # IHC: "A- VS -B"
    return re.sub(r"\s+(?:V/S|Vs\.?|VS\.?|vs\.?|versus|Versus|VERSUS|-\s*VS\s*-)\s+", " v ", title).strip(" .")


def parse_years(spec):
    years = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            years.extend(range(int(a), int(b) + 1))
        elif part:
            years.append(int(part))
    return years


class JudgmentScraper:
    def __init__(self, limit=None, use_ocr=True):
        self.client = PoliteSession()
        self.use_ocr = use_ocr
        self.pdf = PDFExtractor()
        self.cleaner = TextCleaner()
        self.classifier = LegalClassifier()
        self._ocr = None
        self.limit = limit
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.progress = ProgressTracker(str(PROGRESS_FILE))
        self.used_ids = set()
        self.saved_urls = set()
        for _, _, filename in COURTS.values():
            path = OUT_DIR / filename
            if path.exists():
                for line in open(path, encoding="utf-8"):
                    if line.strip():
                        rec = json.loads(line)
                        self.used_ids.add(rec["judgment_id"])
                        self.saved_urls.add(rec["source_url"])
        self.ocr_used = 0

    @property
    def ocr(self):
        if self._ocr is None:
            self._ocr = OCRProcessor()
        return self._ocr

    # ------------------------------------------------------------ helpers
    def _done(self, url):
        return self.progress.is_completed(url) or url in self.saved_urls

    def _unique_id(self, code, year, serial):
        base = f"{code}-{year or 0}-{int(serial):04d}" if str(serial).isdigit() else f"{code}-{year or 0}-{serial}"
        jid, n = base, 2
        while jid in self.used_ids:
            jid = f"{base}-{n}"
            n += 1
        self.used_ids.add(jid)
        return jid

    def _text_from_pdf(self, pdf_bytes, url):
        text = self.pdf.extract_text_from_bytes(pdf_bytes)
        if not self.pdf.is_scanned(text):
            return text, False
        if not self.use_ocr:
            # "OCR is unavailable" makes the URL 'skipped', so a later run with OCR retries it
            raise RuntimeError("scanned PDF and OCR is unavailable (--no-ocr run; rerun without it)")
        if not self.ocr.available:
            raise RuntimeError("scanned PDF and OCR is unavailable (install paddlepaddle/paddleocr)")
        # 200 dpi OCRs faster than the 250 default and read as much text in benchmarks
        images = self.pdf.get_page_images(pdf_bytes, dpi=200)
        ocr_text = self.ocr.ocr_pdf(images)
        self.ocr_used += 1
        logging.getLogger("paklex.ocr").info("OCR used (%d pages, %d words): %s",
                                             len(images), len(ocr_text.split()), url)
        return ocr_text, True

    @staticmethod
    def _strip_roles(s):
        s = re.sub(r"[.…]*\s*\b(?:Appellants?|Petitioners?|Respondents?|Applicants?|Complainants?|"
                   r"Plaintiffs?|Defendants?)\s*(?:\(s\))?\s*(?:No\.\s*\d+)?\s*[.…:]*", " ", s)
        s = re.sub(r"\((?:in|In)\s+[^)]*\)", " ", s)        # "(in C.A.1109 of 2013)"
        s = re.split(r"\s+For the\s+|\s+Through\s*:", s)[0]  # appearance lines that follow
        return " ".join(s.split()).strip(" .,:;…-")

    def _title_from_text(self, text):
        # Supreme Court layout: party / "…Appellant(s)" / Versus / party / "…Respondent(s)"
        lines = [ln.strip() for ln in re.split(r"\n|(?<=\.\.\.)|\s{3,}", text[:3000]) if ln.strip()]
        for i, ln in enumerate(lines):
            if re.fullmatch(r"(?i)v(?:ersu)?s\.?|v/s", ln):
                before = next((self._strip_roles(x) for x in reversed(lines[max(0, i - 4):i])
                               if len(self._strip_roles(x)) > 2), "")
                after = next((self._strip_roles(x) for x in lines[i + 1:i + 5]
                              if len(self._strip_roles(x)) > 2), "")
                if before and after:
                    return normalize_parties(f"{before[:120]} v {after[:120]}")
        head = text[:2000]
        m = re.search(r"([A-Z][^\n]{2,120}?)\s+(?:versus|Versus|VERSUS|Vs\.?|V/S|v\.)\s+([^\n]{2,120})", head)
        if m:
            return normalize_parties(f"{self._strip_roles(m.group(1))} v {self._strip_roles(m.group(2))}")
        return ""

    def build_record(self, code, court, source_url, raw_text, meta, is_scanned):
        text = self.cleaner.clean_judgment_text(raw_text)
        # the raw text still has the PDF's line layout, which the title rules rely on
        title = normalize_parties(meta.get("title")) or self._title_from_text(raw_text or "")
        date = normalize_date(meta.get("date")) or self.cleaner.extract_date_decided(text)
        year = int(date[:4]) if date else self.cleaner.extract_year(text, source_url)
        citation = meta.get("citation") or self.cleaner.extract_citation(text[:400])
        reporter = REPORTER_RE.search(citation or "")
        case_hint = f"{meta.get('case_no', '')} {title}"
        return {
            "judgment_id": self._unique_id(code, year, meta.get("serial") or len(self.used_ids) + 1),
            "court": court,
            "citation": citation,
            "case_title": title,
            "year": year,
            "date_decided": date,
            "judges": meta.get("judges") or self.cleaner.extract_judges(text),
            "case_type": self.cleaner.classify_case_type(text, case_hint),
            "legal_area": self.classifier.classify_legal_area(text, title=case_hint, use_act_overrides=False),
            "statutes_cited": self.cleaner.extract_statutes_cited(text),
            "precedents_cited": self.cleaner.extract_precedents_cited(text),
            "petitioner_arguments": self.cleaner.extract_petitioner_arguments(text),
            "respondent_arguments": self.cleaner.extract_respondent_arguments(text),
            "court_analysis": self.cleaner.extract_court_analysis(text),
            "verdict": self.cleaner.classify_verdict(text),
            "remedy_granted": self.cleaner.extract_remedy(text),
            "full_text": text,
            "source_url": source_url,
            "word_count": len(text.split()),
            "language": self.cleaner.detect_language(text),
            "reported_in": reporter.group(1).replace(" ", "") if reporter else "",
            "is_scanned_pdf": is_scanned,
            "subject_keywords": self.cleaner.extract_keywords(text),
        }

    def _save(self, court_key, record):
        path = OUT_DIR / COURTS[court_key][2]
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({k: record[k] for k in RECORD_FIELDS}, ensure_ascii=False) + "\n")
        self.saved_urls.add(record["source_url"])

    def process_pdf(self, court_key, url, meta):
        """Download, extract, annotate and save one judgment PDF. Returns True on success."""
        code, court, _ = COURTS[court_key]
        if self._done(url):
            return False
        try:
            pdf_bytes = self.pdf.download_pdf(url, self.client, timeout=60)
            if not pdf_bytes:
                self.progress.mark_completed(url, "failed", error="download failed / not a PDF")
                return False
            text, scanned = self._text_from_pdf(pdf_bytes, url)
            record = self.build_record(code, court, url, text, meta, scanned)
            self._save(court_key, record)
            self.progress.mark_completed(url, "success")
            return True
        except Exception as exc:
            status = "skipped" if "OCR is unavailable" in str(exc) else "failed"
            log.error("%s judgment %s: %s", status, url, exc)
            self.progress.mark_completed(url, status, error=exc)
            return False

    def _run_items(self, court_key, items, desc):
        """items: iterable of (pdf_url, meta). Stops after self.limit successes."""
        saved = 0
        items = [(u, m) for u, m in items if not self._done(u)]
        for url, meta in tqdm(items, desc=desc):
            if self.limit and saved >= self.limit:
                break
            if self.process_pdf(court_key, url, meta):
                saved += 1
        self.progress.save_progress()
        return saved

    # ------------------------------------------------------- COURT 1: SCP
    def scrape_scp(self, years):
        saved = 0
        for year in years:
            index_url = SCP_YEAR_URL.format(year=year)
            resp = self.client.get(index_url, timeout=30)
            if resp is None:
                domain = urlparse(index_url).netloc
                if domain in self.client.challenged_domains:
                    log.warning("CommonLII is protected by a Cloudflare browser challenge, so it cannot be "
                                "scraped automatically (bypassing it is out of scope). Falling back to the "
                                "open Hugging Face corpus %s.", SCP_HF_DATASET)
                    return saved + self.scrape_scp_hf()
                continue
            soup = BeautifulSoup(resp.content, "lxml")
            case_urls = []
            for a in soup.find_all("a", href=True):
                full = urljoin(index_url, a["href"])
                if re.search(rf"/pk/cases/PKSC/{year}/\d+\.html$", full):
                    case_urls.append(full)
            case_urls = list(dict.fromkeys(case_urls))
            for case_url in tqdm(case_urls, desc=f"SCP {year}"):
                if self.limit and saved >= self.limit:
                    return saved
                if self._done(case_url):
                    continue
                if self._process_commonlii_case(case_url, year):
                    saved += 1
            self.progress.save_progress()
        return saved

    def _process_commonlii_case(self, case_url, year):
        code, court, _ = COURTS["scp"]
        try:
            resp = self.client.get(case_url, timeout=30)
            if resp is None:
                self.progress.mark_completed(case_url, "failed", error="request failed")
                return False
            soup = BeautifulSoup(resp.content, "lxml")
            page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
            body = soup.find("pre") or soup.find("div", class_="judgment")
            text, scanned, source = (body.get_text("\n") if body else ""), False, case_url
            if len(text.split()) < 150:  # some CommonLII entries only link to a PDF
                pdf_link = next((urljoin(case_url, a["href"]) for a in soup.find_all("a", href=True)
                                 if a["href"].lower().endswith(".pdf")), None)
                if pdf_link:
                    pdf_bytes = self.pdf.download_pdf(pdf_link, self.client)
                    if pdf_bytes:
                        text, scanned = self._text_from_pdf(pdf_bytes, pdf_link)
                elif not body:
                    text = soup.get_text("\n")
            title = re.sub(r"\s*\[\d{4}\]\s*PKSC.*$", "", page_title)
            date_m = re.search(r"\((\d{1,2}\s+\w+\s+\d{4})\)", page_title)
            serial = re.search(r"/(\d+)\.html$", case_url).group(1)
            meta = {"title": title, "date": date_m.group(1) if date_m else "", "serial": serial}
            record = self.build_record(code, court, source, text, meta, scanned)
            if not record["year"]:
                record["year"] = year
            self._save("scp", record)
            self.progress.mark_completed(case_url, "success")
            return True
        except Exception as exc:
            log.exception("SCP case failed: %s", case_url)
            self.progress.mark_completed(case_url, "failed", error=exc)
            return False

    def scrape_scp_hf(self):
        """Import Supreme Court judgments from the open Hugging Face corpus."""
        import pandas as pd

        code, court, _ = COURTS["scp"]
        if not SCP_HF_CACHE.exists():
            resp = self.client.get(SCP_HF_PARQUET, timeout=300)
            if resp is None:
                log.error("Could not download %s", SCP_HF_PARQUET)
                return 0
            SCP_HF_CACHE.parent.mkdir(parents=True, exist_ok=True)
            SCP_HF_CACHE.write_bytes(resp.content)
        try:
            df = pd.read_parquet(SCP_HF_CACHE, columns=["text", "case_details"])
        except Exception as exc:
            log.error("Could not read %s (pyarrow installed?): %s", SCP_HF_CACHE, exc)
            return 0
        saved = 0
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="SCP (Hugging Face)"):
            if self.limit and saved >= self.limit:
                break
            m = re.search(r"'id':\s*'([^']+)'", str(row["case_details"]))
            file_id = m.group(1) if m else f"row{idx}"
            key = f"https://huggingface.co/datasets/{SCP_HF_DATASET}#{file_id}"
            if self._done(key):
                continue
            try:
                stem = re.sub(r"\.pdf$", "", file_id, flags=re.I)          # "C.A.10_2021"
                case_m = re.match(r"(.*?)(\d+)_(\d{4})$", stem)
                case_no = f"{case_m.group(1)} {case_m.group(2)}/{case_m.group(3)}" if case_m else stem
                meta = {"case_no": case_no, "serial": str(idx + 1)}
                record = self.build_record(code, court, key, str(row["text"] or ""), meta, False)
                if not record["year"] and case_m:
                    record["year"] = int(case_m.group(3))
                self._save("scp", record)
                self.progress.mark_completed(key, "success")
                saved += 1
            except Exception as exc:
                log.error("SCP corpus row %s failed: %s", file_id, exc)
                self.progress.mark_completed(key, "failed", error=exc)
        self.progress.save_progress()
        return saved

    def scrape_scp_local(self, folder):
        """Import Supreme Court judgments downloaded manually (PDF/HTML/TXT)."""
        code, court, _ = COURTS["scp"]
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".pdf", ".html", ".htm", ".txt"))
        saved = 0
        for path in tqdm(files, desc="SCP local files"):
            if self.limit and saved >= self.limit:
                break
            key = path.resolve().as_uri()
            if self._done(key):
                continue
            try:
                if path.suffix.lower() == ".pdf":
                    data = path.read_bytes()
                    text, scanned = self._text_from_pdf(data, key)
                elif path.suffix.lower() == ".txt":
                    text, scanned = path.read_text(encoding="utf-8", errors="replace"), False
                else:
                    soup = BeautifulSoup(path.read_bytes(), "lxml")
                    node = soup.find("pre") or soup.find("div", class_="judgment") or soup
                    text, scanned = node.get_text("\n"), False
                meta = {"title": path.stem.replace("_", " ")}
                record = self.build_record(code, court, key, text, meta, scanned)
                self._save("scp", record)
                self.progress.mark_completed(key, "success")
                saved += 1
            except Exception as exc:
                log.error("SCP local file failed: %s: %s", path, exc)
                self.progress.mark_completed(key, "failed", error=exc)
        self.progress.save_progress()
        return saved

    # ------------------------------------------------------- COURT 2: LHC
    @staticmethod
    def _lhc_rows(html):
        """Parse LHC results tables into (pdf_url, meta) items."""
        soup = BeautifulSoup(html, "lxml")
        items = []
        for row in soup.find_all("tr"):
            link = next((a["href"] for a in row.find_all("a", href=True) if a["href"].lower().endswith(".pdf")), None)
            if not link:
                continue
            cells = [c.get_text(" ", strip=True) for c in row.find_all("td")]
            serial_m = re.search(r"(\d{4})LHC(\d+)\.pdf", link)
            meta = {"serial": serial_m.group(2) if serial_m else "",
                    "list_year": serial_m.group(1) if serial_m else ""}
            if len(cells) >= 7:      # per-year results: Sr, Case#, Title, Judge, Date, LHC cit., Other cit.
                meta.update(case_no=cells[1], title=cells[2], judges=cells[3], date=cells[4])
                other = REPORTER_RE.search(cells[6] or "")
                reporter_cit = re.split(r"\s*\(|,", cells[6])[0].strip() if other and cells[6] else ""
                meta["citation"] = reporter_cit if re.match(r"\d{4}\s+\w+", reporter_cit) else cells[5]
            else:                    # latest-judgments table: one text cell
                desc = cells[-1] if cells else ""
                m = re.match(r"(.*?)\s*\((.+?)\)\s+by\s+(.+?)\s+Tag Line:", desc)
                if m:
                    meta.update(case_no=m.group(1), title=m.group(2), judges=m.group(3))
                if serial_m:
                    meta["citation"] = f"{serial_m.group(1)} LHC {serial_m.group(2)}"
            items.append((link, meta))
        return items

    def scrape_lhc(self, years):
        items = []
        resp = self.client.get(LHC_LISTING_URL, timeout=60)
        if resp is not None:
            items.extend(self._lhc_rows(resp.content))
        for year in years:
            params = {"year": year, "debug": 0, "courtName": "All Courts", "caseNumber": "", "citationTag": "",
                      "partyName": "", "decisionDate0": "", "decisionDate1": "", "uploadDate": "", "uploadDate1": ""}
            resp = self.client.get(LHC_RESULTS_URL, params=params, timeout=180)
            if resp is not None:
                rows = self._lhc_rows(resp.content)
                log.info("LHC %s: %d judgments listed", year, len(rows))
                items.extend(rows)
        merged = {}
        for url, meta in items:   # per-year rows carry richer metadata, so prefer them
            if url not in merged or len(meta) > len(merged[url]):
                merged[url] = meta
        if years:
            wanted = {str(y) for y in years}
            merged = {u: m for u, m in merged.items()
                      if (normalize_date(m.get("date"))[:4] or m.get("list_year")) in wanted}
        return self._run_items("lhc", list(merged.items()), "LHC")

    # ------------------------------------------------------- COURT 3: SHC
    def _shc_items(self, html):
        soup = BeautifulSoup(html, "lxml")
        items = []
        for quote_el in soup.find_all("blockquote"):
            a = quote_el.find("a", href=re.compile(r"download-file\.php"))
            if not a:
                continue
            url = urljoin(SHC_BASE, a["href"])
            qs = parse_qs(urlparse(url).query)
            heading = re.sub(r"^\s*\d+\.\s*", "", " ".join(a.get_text(" ", strip=True).split()))
            m = re.match(r"(.*?\d+/\d{4})\s*(?:\((?:S|D)\.B\.\))?\s*(.*?)\s+(Sindh High Court.*|High Court of Sindh.*)?$",
                         heading)
            case_no, title = (m.group(1), m.group(2)) if m else ("", heading)
            judge_el = quote_el.find("span", class_="text-success")
            date_el = quote_el.find("cite")
            serial = ""
            try:
                decoded = base64.b64decode(qs.get("doc", [""])[0] + "==").decode("ascii", "ignore")
                serial = re.match(r"\d+", decoded).group(0)
            except Exception:
                pass
            citation = unquote_plus(qs.get("citation", [""])[0]).split(",")[0].strip()
            judges = judge_el.get_text(" ", strip=True).replace("(Author)", "").strip() if judge_el else ""
            date = date_el.get_text(" ", strip=True).replace("Order Date:", "").strip() if date_el else ""
            items.append((url, {"case_no": case_no, "title": title, "judges": judges, "date": date,
                                "citation": citation, "serial": serial}))
        return items

    def scrape_shc(self, years):
        items = []
        for listing in SHC_LISTING_URLS:
            resp = self.client.get(listing, timeout=120)
            if resp is None:
                continue
            found = self._shc_items(resp.content)
            if not found:     # portal changed to a search form: submit an empty search
                resp = self.client.post(listing, data={}, timeout=120)
                found = self._shc_items(resp.content) if resp is not None else []
            log.info("SHC %s: %d judgments listed", listing, len(found))
            items.extend(found)
        items = list({u: m for u, m in items}.items())
        if years:
            wanted = {str(y) for y in years}
            items = [(u, m) for u, m in items if not m["date"] or normalize_date(m["date"])[:4] in wanted]
        return self._run_items("shc", items, "SHC")

    # ------------------------------------------------------- COURT 4: IHC
    @staticmethod
    def _ihc_item(rec):
        attachment = rec.get("ATTACHMENTS") or ""
        if not attachment.lower().endswith(".pdf"):
            return None
        url = requote_uri(IHC_BASE + quote(attachment, safe="/%()._-"))
        citation = rec.get("O_CITATION") or rec.get("O_CITATION_IMP") or ""
        if "awaited" in citation.lower():
            citation = ""
        serial = rec.get("O_ID") or (re.search(r"/judgements/(\d+)/", attachment) or [None, ""])[1]
        return url, {
            "case_no": rec.get("CASENO", ""),
            "title": rec.get("TITLE") or rec.get("PARTIES") or "",
            "judges": rec.get("AUTHOR_JUDGES") or rec.get("BENCHNAME") or "",
            "date": rec.get("DDATE", ""),
            "citation": citation,
            "serial": str(serial),
        }

    def scrape_ihc(self, years):
        records = []
        resp = self.client.post(IHC_LATEST_URL, json={}, timeout=60)
        if resp is not None:
            try:
                records.extend(json.loads(resp.json()["d"]))
            except Exception as exc:
                log.error("IHC latest judgments could not be parsed: %s", exc)
        for year in years:
            for afr in ("1", "0"):          # approved-for-reporting first, then the rest
                payload = {"PCASENO": "0", "PJUG": "0", "PADV": "0", "PYEAR": str(year), "pPrty": "",
                           "PDDATE": "01/01/1900", "PLANDMARK": "0", "PAFR": afr}
                resp = self.client.post(IHC_SEARCH_URL, json=payload, timeout=180)
                if resp is None:
                    continue
                try:
                    data = resp.json()["d"]
                    found = [] if data == '"empty"' else json.loads(data)
                except Exception as exc:
                    log.error("IHC search %s/%s could not be parsed: %s", year, afr, exc)
                    continue
                log.info("IHC case-year %s (AFR=%s): %d judgments listed", year, afr, len(found))
                records.extend(found)
        items = [it for it in (self._ihc_item(r) for r in records) if it]
        items = list({u: m for u, m in items}.items())
        return self._run_items("ihc", items, "IHC")

    # ------------------------------------------------------------ combine
    def combine(self):
        out = OUT_DIR / "all_judgments.jsonl"
        seen, records = set(), []
        for _, _, filename in COURTS.values():
            path = OUT_DIR / filename
            if not path.exists():
                continue
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    if rec["judgment_id"] not in seen:
                        seen.add(rec["judgment_id"])
                        records.append(rec)
        with open(out, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return records

    @staticmethod
    def print_stats(records):
        print("\n" + "=" * 60)
        print("COURT JUDGMENTS - FINAL STATISTICS")
        print("=" * 60)
        print(f"Total judgments collected: {len(records)}")
        print("\nPer court:")
        for court, n in Counter(r["court"] for r in records).most_common():
            print(f"  {court:<30} {n:>6}")
        scanned = sum(1 for r in records if r["is_scanned_pdf"])
        print(f"\nScanned PDFs (OCR): {scanned}   Text PDFs/HTML: {len(records) - scanned}")
        for label, key in (("Case type", "case_type"), ("Verdict", "verdict")):
            print(f"\n{label} distribution:")
            for value, n in Counter(r[key] for r in records).most_common():
                print(f"  {value:<30} {n:>6}")
        if records:
            print(f"\nAverage word count: {sum(r['word_count'] for r in records) / len(records):.0f}")


def main():
    parser = argparse.ArgumentParser(description="Scrape Pakistani court judgments for PakLex")
    parser.add_argument("--courts", default="scp,lhc,shc,ihc", help="comma list of scp,lhc,shc,ihc")
    parser.add_argument("--years", default="2015-2024", help="e.g. 2015-2024 or 2019,2023")
    parser.add_argument("--limit", type=int, help="max new judgments per court (testing)")
    parser.add_argument("--scp-local-dir", help="folder of manually downloaded SCP judgments to import")
    parser.add_argument("--scp-source", choices=["commonlii", "hf"], default="commonlii",
                        help="commonlii (falls back to hf when blocked) or hf = Hugging Face corpus only")
    parser.add_argument("--progress-file", help="alternative progress CSV (to run two courts in parallel)")
    parser.add_argument("--no-ocr", action="store_true",
                        help="skip scanned PDFs (marked 'skipped') for a fast first pass; OCR them in a later run")
    args = parser.parse_args()
    global PROGRESS_FILE
    if args.progress_file:
        PROGRESS_FILE = Path(args.progress_file)

    setup_logging(str(LOG_DIR))
    print("=" * 60)
    print("  PakLex Dataset Builder - Court Judgments")
    print("  Supreme Court | Lahore HC | Sindh HC | Islamabad HC")
    print("=" * 60)
    for sub in ("court_judgments", "statutes", "constitution", "logs"):
        (ROOT / "output" / sub).mkdir(parents=True, exist_ok=True)

    years = parse_years(args.years)
    courts = [c.strip().lower() for c in args.courts.split(",") if c.strip()]
    scraper = JudgmentScraper(limit=args.limit, use_ocr=not args.no_ocr)
    try:
        for court in courts:
            try:
                if court == "scp":
                    if args.scp_local_dir:
                        n = scraper.scrape_scp_local(args.scp_local_dir)
                    elif args.scp_source == "hf":
                        n = scraper.scrape_scp_hf()
                    else:
                        n = scraper.scrape_scp(years)
                elif court == "lhc":
                    n = scraper.scrape_lhc(years)
                elif court == "shc":
                    n = scraper.scrape_shc(years)
                elif court == "ihc":
                    n = scraper.scrape_ihc(years)
                else:
                    log.error("Unknown court '%s'", court)
                    continue
                print(f"{COURTS[court][1]}: {n} new judgments saved")
            except Exception:
                log.exception("Court %s aborted unexpectedly; continuing with the next court", court)
        scraper.progress.save_progress()
        records = scraper.combine()
        scraper.print_stats(records)
        stats = scraper.progress.get_stats()
        print(f"\nProgress file: {stats['success']} success, {stats['failed']} failed, {stats['skipped']} skipped")
    finally:
        scraper.client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
