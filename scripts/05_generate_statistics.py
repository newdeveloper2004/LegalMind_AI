"""PakLex script 05 - dataset statistics report.

Prints the report and writes it to output/logs/dataset_stats.log.
Uses the validated files from script 04 when they exist.
"""

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
STATS_FILE = OUT / "logs" / "dataset_stats.log"

CASE_TYPES = ["Land and Property", "Criminal Matter", "Family Law", "Civil Dispute", "Commercial Dispute",
              "Constitutional Petition", "Employment Dispute"]
VERDICTS = ["Appeal Allowed", "Appeal Dismissed", "Petition Accepted", "Petition Dismissed", "Case Remanded"]
LANGUAGES = ["English", "Mixed", "Urdu"]
STATUTE_AREAS = ["Contract Law", "Criminal Law", "Civil Procedure", "Property Law", "Tenancy Law",
                 "Employment Law", "Corporate Law", "Tax Law", "Family Law"]
COURT_LABELS = [("Supreme Court of Pakistan", "Supreme Court (SCP):"),
                ("Lahore High Court", "Lahore High Court (LHC):"),
                ("Sindh High Court", "Sindh High Court (SHC):"),
                ("Islamabad High Court", "Islamabad High Court (IHC):")]


def pct(n, total):
    return f"{n} ({n / total * 100:.0f}%)" if total else "0 (0%)"


def load_judgments():
    for name in ("cleaned_judgments.jsonl", "all_judgments.jsonl"):
        path = OUT / "court_judgments" / name
        if path.exists() and path.stat().st_size:
            return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()], name
    return [], None


def load_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


def main():
    lines = []
    say = lines.append
    corpus_words = 0
    entries = 0

    say("PAKLEX DATASET STATISTICS")
    say("==========================")
    say("")

    # ---------------------------------------------------------- judgments
    judgments, source = load_judgments()
    n = len(judgments)
    entries += n
    say("SUB-DATASET 1: COURT JUDGMENTS" + (f"  [{source}]" if source else ""))
    say(f"  {'Total judgments:':<28}{n}")
    courts = Counter(j["court"] for j in judgments)
    for court, label in COURT_LABELS:
        say(f"  {label:<28}{courts.get(court, 0)}")
    say("")
    say("  By Case Type:")
    types = Counter(j["case_type"] for j in judgments)
    for t in CASE_TYPES:
        say(f"    {t + ':':<26}{pct(types.get(t, 0), n)}")
    say(f"    {'Other:':<26}{pct(sum(v for k, v in types.items() if k not in CASE_TYPES), n)}")
    say("")
    say("  By Verdict:")
    verdicts = Counter(j["verdict"] for j in judgments)
    for v in VERDICTS:
        say(f"    {v + ':':<26}{pct(verdicts.get(v, 0), n)}")
    say(f"    {'Other:':<26}{pct(sum(c for k, c in verdicts.items() if k not in VERDICTS), n)}")
    say("")
    say("  By Language:")
    langs = Counter(j["language"] for j in judgments)
    for lang in LANGUAGES:
        say(f"    {lang + ':':<26}{pct(langs.get(lang, 0), n)}")
    say("")
    words = [j["word_count"] for j in judgments]
    years = [j["year"] for j in judgments if isinstance(j.get("year"), int)]
    corpus_words += sum(words)
    say(f"  {'Scanned PDFs (needed OCR):':<28}{pct(sum(1 for j in judgments if j['is_scanned_pdf']), n)}")
    say(f"  {'Average word count:':<28}{(sum(words) / n if n else 0):.0f} words")
    say(f"  {'Shortest judgment:':<28}{min(words) if words else 0} words")
    say(f"  {'Longest judgment:':<28}{max(words) if words else 0} words")
    say(f"  {'Year range:':<28}{(str(min(years)) + ' to ' + str(max(years))) if years else 'n/a'}")
    say("")

    # ----------------------------------------------------------- statutes
    st = load_csv(OUT / "statutes" / "all_statutes.csv")
    say("SUB-DATASET 2: STATUTORY SECTIONS")
    say(f"  {'Total sections:':<28}{len(st)}")
    say(f"  {'Total Acts covered:':<28}{st['act_name'].nunique() if len(st) else 0}")
    say("")
    say("  By Legal Area:")
    areas = st["legal_area"].value_counts() if len(st) else pd.Series(dtype=int)
    for area in STATUTE_AREAS:
        say(f"    {area + ':':<26}{int(areas.get(area, 0))} sections")
    say(f"    {'Other:':<26}{int(areas[[a for a in areas.index if a not in STATUTE_AREAS]].sum()) if len(st) else 0} sections")
    say("")
    if len(st):
        entries += len(st)
        corpus_words += int(st["word_count"].sum())
        say(f"  {'Sections with Explanations:':<28}{int(st['has_explanation'].sum())}")
        say(f"  {'Sections with Exceptions:':<28}{int(st['has_exception'].sum())}")
        say(f"  {'Average section length:':<28}{st['word_count'].mean():.0f} words")
        say("")
        say("  Top 10 Acts by section count:")
        for i, (act, c) in enumerate(st["act_name"].value_counts().head(10).items(), start=1):
            say(f"    {i}. {act}: {c} sections")
    say("")

    # ------------------------------------------------------- constitution
    ca = load_csv(OUT / "constitution" / "constitution_articles.csv")
    cs = load_csv(OUT / "constitution" / "constitution_schedules.csv")
    say("SUB-DATASET 3: CONSTITUTION")
    if len(ca):
        entries += len(ca) + len(cs)
        corpus_words += int(ca["word_count"].sum()) + (int(cs["word_count"].sum()) if len(cs) else 0)
        articles = ca[ca["article_number"].astype(str) != "Preamble"]
        say(f"  {'Total Articles:':<28}{len(articles)}")
        say(f"  {'Total Schedules:':<28}{len(cs)}")
        say(f"  {'Fundamental Rights:':<28}{int(articles['is_fundamental_right'].sum())} (Articles 8-28)")
        say(f"  {'Directive Principles:':<28}{int(articles['is_directive_principle'].sum())} (Articles 29-40)")
        say(f"  {'Articles with amendments:':<28}{int(articles['has_been_amended'].sum())}")
        say(f"  {'Average Article length:':<28}{articles['word_count'].mean():.0f} words")
    else:
        say("  No Constitution data found")
    say("")

    # ---------------------------------------------------------------- Q&A
    qa_path = OUT / "qa" / "qa_pairs.jsonl"
    qa = [json.loads(line) for line in open(qa_path, encoding="utf-8") if line.strip()] if qa_path.exists() else []
    say("SUB-DATASET 4: Q&A PAIRS")
    if qa:
        nq = len(qa)
        entries += nq
        say(f"  {'Total pairs:':<28}{nq}")
        for title, key in (("By Type", "qa_type"), ("By Language", "language"), ("By Agent", "agent"),
                           ("By Source Type", "source_type"), ("By Generation Method", "generation_method")):
            say("")
            say(f"  {title}:")
            for k, c in Counter(r[key] for r in qa).most_common():
                say(f"    {str(k) + ':':<26}{pct(c, nq)}")
        say("")
        say("  Top Legal Areas:")
        for k, c in Counter(r.get("legal_area") or "n/a" for r in qa).most_common(8):
            say(f"    {k + ':':<26}{pct(c, nq)}")
        scored = [r["judge_score"] for r in qa if r.get("judge_score") is not None]
        qa_words = [len(r["question"].split()) + len(r["answer"].split()) for r in qa]
        say("")
        say(f"  {'AI-judged pairs:':<28}{len(scored)} (all kept pairs scored >= 4; "
            f"{sum(1 for s in scored if s == 5)} scored 5)")
        say(f"  {'Avg question+answer:':<28}{sum(qa_words) / nq:.0f} words")
        say(f"  {'Distinct sources used:':<28}{len({'|'.join(r['source_ids']) for r in qa})}")
        say(f"  {'Validation report:':<28}output/logs/qa_validation_report.txt")
    else:
        say("  No Q&A data found (run scripts 06-08)")
    say("")

    # ------------------------------------------------------------ overall
    # one canonical file per sub-dataset (per-court and per-category files are subsets)
    canonical = [OUT / "court_judgments" / (source or "all_judgments.jsonl"),
                 OUT / "statutes" / "all_statutes.csv",
                 OUT / "constitution" / "constitution_articles.csv",
                 OUT / "constitution" / "constitution_schedules.csv",
                 qa_path]
    size = sum(p.stat().st_size for p in canonical if p.exists())
    say("OVERALL PAKLEX TOTALS")
    say(f"  {'Total entries:':<28}{entries}  (incl. {len(qa)} Q&A pairs)")
    say(f"  {'Total words in corpus:':<28}{corpus_words}")
    say(f"  {'Estimated size:':<28}{size / 1_048_576:.1f} MB")
    say(f"  {'Collection completed:':<28}{datetime.now().isoformat(timespec='seconds')}")

    report = "\n".join(lines)
    print(report)
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATS_FILE.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved to {STATS_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
