"""PakLex script 04 - validate and clean the scraped sub-datasets.

Run after scripts 01-03. Produces:
  output/court_judgments/cleaned_judgments.jsonl    valid judgments
  output/logs/invalid_judgments.jsonl               rejected judgments + reasons
  output/statutes/all_statutes.csv                  rewritten without invalid/duplicate rows
  output/logs/invalid_statutes.csv                  rejected statute rows + reasons
  output/logs/validation_report.txt                 summary report
"""

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.classifier import LEGAL_AREAS                     # noqa: E402
from utils.text_cleaner import ALLOWED_VERDICTS, PRIVATE_USE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JUDG_DIR = ROOT / "output" / "court_judgments"
STAT_DIR = ROOT / "output" / "statutes"
CONST_DIR = ROOT / "output" / "constitution"
LOG_DIR = ROOT / "output" / "logs"

MIN_JUDGMENT_WORDS = 100
MIN_SECTION_WORDS = 10
FIRST_YEAR = 1947
# The spec says 2025; judgments decided in the current year are valid too.
LAST_YEAR = datetime.now().year

# Same mapping as script 02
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


class DataValidator:
    def __init__(self):
        self.report = []

    def _say(self, line=""):
        print(line)
        self.report.append(line)

    # --------------------------------------------------------- judgments
    def validate_judgments(self):
        self._say("=" * 60)
        self._say("COURT JUDGMENTS")
        self._say("=" * 60)
        path = JUDG_DIR / "all_judgments.jsonl"
        if not path.exists() or path.stat().st_size == 0:
            self._say(f"No judgments found at {path.relative_to(ROOT)} - skipped")
            return
        records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        glyph_fixed = 0
        for rec in records:
            text = rec.get("full_text") or ""
            if PRIVATE_USE.search(text):
                # Records saved before the cleaner stripped unmapped legacy-font glyphs
                text = re.sub(r"[ \t]+", " ", PRIVATE_USE.sub("", text))
                rec["full_text"] = re.sub(r"\n{3,}", "\n\n", text).strip()
                rec["word_count"] = len(rec["full_text"].split())
                glyph_fixed += 1
        seen_ids = Counter(r.get("judgment_id") for r in records)
        valid, invalid, reasons = [], [], Counter()
        already = set()
        for rec in records:
            problems = []
            for field in ("judgment_id", "court", "full_text"):
                if not rec.get(field):
                    problems.append(f"missing {field}")
            if len(str(rec.get("full_text", "")).split()) < MIN_JUDGMENT_WORDS:
                problems.append(f"full_text under {MIN_JUDGMENT_WORDS} words")
            jid = rec.get("judgment_id")
            if seen_ids[jid] > 1 and jid in already:
                problems.append("duplicate judgment_id")
            already.add(jid)
            if rec.get("verdict") not in ALLOWED_VERDICTS:
                problems.append(f"invalid verdict '{rec.get('verdict')}'")
            year = rec.get("year")
            if not isinstance(year, int) or not FIRST_YEAR <= year <= LAST_YEAR:
                problems.append(f"year outside {FIRST_YEAR}-{LAST_YEAR}")
            if problems:
                reasons.update(problems)
                invalid.append({**rec, "validation_errors": problems})
            else:
                valid.append(rec)

        with open(JUDG_DIR / "cleaned_judgments.jsonl", "w", encoding="utf-8") as fh:
            for rec in valid:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "invalid_judgments.jsonl", "w", encoding="utf-8") as fh:
            for rec in invalid:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._say(f"Records checked: {len(records)}")
        self._say(f"Legacy-font glyphs stripped from: {glyph_fixed} records")
        self._say(f"Valid:           {len(valid)}  -> court_judgments/cleaned_judgments.jsonl")
        self._say(f"Invalid:         {len(invalid)}  -> logs/invalid_judgments.jsonl")
        if reasons:
            self._say("Reasons for invalidity:")
            for reason, n in reasons.most_common():
                self._say(f"  {reason:<40} {n}")
        self._say()

    # ---------------------------------------------------------- statutes
    def validate_statutes(self):
        self._say("=" * 60)
        self._say("STATUTORY SECTIONS")
        self._say("=" * 60)
        path = STAT_DIR / "all_statutes.csv"
        if not path.exists():
            self._say(f"No statutes found at {path.relative_to(ROOT)} - skipped")
            return
        # All columns as text: otherwise pandas rewrites years with gaps as floats ("2021.0")
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        total = len(df)
        errors = pd.Series([[] for _ in range(total)], index=df.index)

        def flag(mask, message):
            for idx in df.index[mask]:
                errors[idx] = errors[idx] + [message]

        for field in ("section_id", "act_name", "section_text"):
            flag(df[field].isna() | (df[field].astype(str).str.strip() == ""), f"missing {field}")
        flag(df["section_text"].fillna("").astype(str).str.split().str.len() < MIN_SECTION_WORDS,
             f"section_text under {MIN_SECTION_WORDS} words")
        flag(~df["legal_area"].isin(LEGAL_AREAS), "invalid legal_area")
        flag(df.duplicated(subset="section_id", keep="first"), "duplicate section_id")

        bad = errors.str.len() > 0
        reasons = Counter(msg for errs in errors[bad] for msg in errs)
        rejected = df[bad].assign(validation_errors=errors[bad].str.join("; "))
        clean = df[~bad]
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        rejected.to_csv(LOG_DIR / "invalid_statutes.csv", index=False, encoding="utf-8-sig")
        clean.to_csv(path, index=False, encoding="utf-8-sig")
        for filename, areas in CATEGORY_FILES.items():
            clean[clean["legal_area"].isin(areas)].to_csv(STAT_DIR / filename, index=False, encoding="utf-8-sig")

        self._say(f"Rows checked:    {total}")
        self._say(f"Valid rows kept: {len(clean)}  -> statutes/all_statutes.csv (+ category files)")
        self._say(f"Rows removed:    {len(rejected)}  -> logs/invalid_statutes.csv")
        for reason, n in reasons.most_common():
            self._say(f"  {reason:<40} {n}")
        self._say(f"Acts covered:    {clean['act_name'].nunique()}")
        self._say()

    # ------------------------------------------------------ constitution
    def validate_constitution(self):
        self._say("=" * 60)
        self._say("CONSTITUTION")
        self._say("=" * 60)
        path = CONST_DIR / "constitution_articles.csv"
        if not path.exists():
            self._say(f"No Constitution file at {path.relative_to(ROOT)} - skipped")
            return
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"article_number": str})
        numbers = df["article_number"].astype(str).str.extract(r"^(\d+)")[0].dropna().astype(int)
        missing = sorted(set(range(1, 281)) - set(numbers))
        empty = df[df["article_text"].isna() | (df["article_text"].astype(str).str.strip() == "")]
        self._say(f"Rows: {len(df)} (Articles incl. lettered ones such as 25A, plus Preamble)")
        self._say(f"Articles 1-280 present: {280 - len(missing)}/280")
        self._say(f"Missing Article numbers: {', '.join(map(str, missing)) if missing else 'none'}")
        if len(empty):
            omitted = empty["article_title"].astype(str).str.lower().isin(["omitted", "repealed"])
            self._say(f"Articles with empty article_text: {len(empty)} "
                      f"({int(omitted.sum())} are marked Omitted/Repealed in the source)")
            for _, row in empty[~omitted].iterrows():
                self._say(f"  empty: Article {row['article_number']} - {row['article_title']}")
        else:
            self._say("Articles with empty article_text: none")
        self._say()

    def generate_validation_report(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = LOG_DIR / "validation_report.txt"
        header = ["PAKLEX VALIDATION REPORT",
                  f"Generated: {datetime.now().isoformat(timespec='seconds')}", ""]
        out.write_text("\n".join(header + self.report) + "\n", encoding="utf-8")
        print(f"Report written to {out.relative_to(ROOT)}")


def main():
    validator = DataValidator()
    validator.validate_judgments()
    validator.validate_statutes()
    validator.validate_constitution()
    validator.generate_validation_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
