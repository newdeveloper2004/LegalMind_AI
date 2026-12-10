"""PakLex -> RAG chunks for LegalMind retrieval.

Input : output/statutes/all_statutes.csv
        output/constitution/constitution_articles.csv, constitution_schedules.csv
        output/court_judgments/cleaned_judgments.jsonl
Output: output/rag/chunks.jsonl        one chunk per line (text + metadata)
        output/logs/chunk_report.txt   counts, size distribution, sample chunks

Chunking follows each source's own structure:
  * statute section / Constitution Article / schedule -> one chunk; split into ~TARGET-word parts (at
    subsection, then sentence boundaries) only when longer than MAX_WORDS.
  * judgment -> paragraphs grouped into ~TARGET-word windows; a paragraph that is too long is split at
    sentence boundaries; consecutive windows share ~OVERLAP words so a point on a boundary is not lost.

`header` uses the exact passage headers of the fine-tuning prompts (scripts/09_build_finetune_data.py), so the
RAG prompt can be rendered as "[i] {header}:\n{text}" just like training. Sizes are counted in words;
TOK_PER_WORD (1.45) converts to Llama 3 tokens: TARGET 300 words ~ 435 tokens.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
TOK_PER_WORD = 1.45

csv.field_size_limit(10 ** 9)


def clean(text):
    """Drop U+FFFD characters, '___' scrape artefacts and runs of spaces; keep paragraph breaks."""
    t = str(text or "").replace("�", "").replace("\r", "")
    t = re.sub(r"_{2,}", " ", t)
    t = re.sub(r"[ \t ]{2,}", " ", t)
    t = re.sub(r"\n[ \t]+", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def nwords(s):
    return len(s.split())


# sentence end: . ? ! ; followed by space + capital/digit/bracket/quote; avoids splitting "S. 302", "No.10", "v."
_SENT = re.compile(r"(?<=[.?!;])\s+(?=[\"'(\[A-Z0-9])")
_ABBR = re.compile(r"(?:\b(?:No|Nos|S|Ss|Sec|Art|Arts|Mr|Mrs|Ms|Dr|Messrs|M/s|vs|v|Vol|p|pp|para|paras|Cr|Crl|"
                   r"PLD|SCMR|CLC|YLR|MLD|PLC|PTD|CLD|J|CJ|Ltd|Pvt|Co|Inc|i\.e|e\.g|etc|viz|Ord|Govt|Dy|Addl|"
                   r"Jr|Sr|St|Hon|[A-Z])\.)$")


def sentences(text):
    parts, out = _SENT.split(text), []
    for p in parts:
        if out and _ABBR.search(out[-1]):
            out[-1] += " " + p          # previous piece ended in an abbreviation: not a real sentence end
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def hard_split(text, size):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, len(w), size)]


def units(text, size, sub_re=None):
    """Break text into pieces of at most `size` words: paragraphs -> (subsections) -> sentences -> words."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if nwords(para) <= size:
            out.append(para)
            continue
        pieces = [x for x in re.split(sub_re, para) if x.strip()] if sub_re else [para]
        for piece in pieces:
            if nwords(piece) <= size:
                out.append(piece.strip())
                continue
            for s in sentences(piece):
                out.extend([s] if nwords(s) <= size else hard_split(s, size))
    return out


def tail_words(chunk_units, overlap):
    """Trailing whole units worth about `overlap` words (or the last `overlap` words of the last unit)."""
    carry, n = [], 0
    for u in reversed(chunk_units):
        if n + nwords(u) > overlap:
            break
        carry.insert(0, u)
        n += nwords(u)
    if not carry and chunk_units:
        carry = [" ".join(chunk_units[-1].split()[-overlap:])]
    return carry


def window(pieces, target, overlap, min_words):
    """Group pieces into windows of about `target` words, consecutive windows sharing ~`overlap` words."""
    chunks, cur, cur_n, fresh = [], [], 0, 0
    for p in pieces:
        n = nwords(p)
        if fresh and cur_n + n > target:
            chunks.append(cur)
            cur = tail_words(cur, overlap) if overlap else []
            cur_n, fresh = sum(nwords(x) for x in cur), 0
        cur.append(p)
        cur_n += n
        fresh += 1
    if fresh:
        if chunks and sum(nwords(x) for x in cur[-fresh:]) < min_words:
            chunks[-1].extend(cur[-fresh:])          # tiny tail: append to the previous window
        else:
            chunks.append(cur)
    return [" ".join(c) for c in chunks]


SUBSECTION = r"\s(?=\(\d+[A-Z]?\)\s)"     # "(1) ", "(2A) " inside a statute section


def emit(f, stats, base, text_parts):
    n = len(text_parts)
    for i, t in enumerate(text_parts, 1):
        rec = dict(base)
        rec["chunk_id"] = f"{base['doc_id']}#{i}"
        rec["part"], rec["n_parts"] = i, n
        rec["text"] = t
        rec["n_words"] = nwords(t)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[base["doc_type"]].append(rec["n_words"])


def chunk_short_doc(text, a):
    """Statute section / Article / schedule: whole if it fits, else ~TARGET-word parts without overlap."""
    if nwords(text) <= a.max_words:
        return [" ".join(text.split())]
    return window(units(text, a.target, SUBSECTION), a.target, 0, a.min_words)


def run(a):
    rag = os.path.join(ROOT, "application", "output", "rag")      # the app's index folder
    os.makedirs(rag, exist_ok=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    out_path = os.path.join(rag, "chunks.jsonl")
    stats = {"statute": [], "constitution": [], "schedule": [], "judgment": []}
    skipped = Counter()
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        # ---------------- statutes
        with open(os.path.join(OUT, "statutes", "all_statutes.csv"), encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                text = clean(r["section_text"])
                if nwords(text) < 3:
                    skipped["statute: empty"] += 1
                    continue
                base = {"doc_id": r["section_id"], "doc_type": "statute",
                        "header": f"Section {r['section_number']}, {r['act_name']}",
                        "title": r["section_title"], "act_name": r["act_name"], "act_year": r["act_year"],
                        "section_number": r["section_number"], "chapter": r["chapter"],
                        "legal_area": r["legal_area"], "source_url": r["source_url"]}
                emit(f, stats, base, chunk_short_doc(text, a))
        # ---------------- Constitution
        with open(os.path.join(OUT, "constitution", "constitution_articles.csv"),
                  encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                text = clean(r["article_text"])
                if nwords(text) < 3:
                    skipped["constitution: empty"] += 1
                    continue
                base = {"doc_id": r["article_id"], "doc_type": "constitution",
                        "header": f"Article {r['article_number']}, Constitution of Pakistan 1973",
                        "title": r["article_title"], "article_number": r["article_number"],
                        "part_title": r["part_title"], "chapter_title": r["chapter_title"],
                        "is_fundamental_right": r["is_fundamental_right"] == "True",
                        "source_url": r["source_url"]}
                emit(f, stats, base, chunk_short_doc(text, a))
        with open(os.path.join(OUT, "constitution", "constitution_schedules.csv"),
                  encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                text = clean(r["schedule_text"])
                if nwords(text) < 3:
                    skipped["schedule: empty"] += 1
                    continue
                num = r["schedule_number"]
                label = num if num.lower() == "annex" else f"Schedule {num}"
                base = {"doc_id": r["schedule_id"], "doc_type": "schedule",
                        "header": f"{label} ({r['schedule_title']}), Constitution of Pakistan 1973",
                        "title": r["schedule_title"], "related_article": r["related_article"]}
                emit(f, stats, base, chunk_short_doc(text, a))
        # ---------------- judgments
        seen = set()
        with open(os.path.join(OUT, "court_judgments", "cleaned_judgments.jsonl"), encoding="utf-8") as fh:
            for k, line in enumerate(fh, 1):
                if a.limit and k > a.limit:
                    break
                j = json.loads(line)
                text = clean(j.get("full_text", ""))
                if nwords(text) < a.min_words:
                    skipped["judgment: too short"] += 1
                    continue
                h = hashlib.md5(" ".join(text.split()).encode("utf-8")).hexdigest()
                if h in seen:
                    skipped["judgment: duplicate text"] += 1
                    continue
                seen.add(h)
                base = {"doc_id": j["judgment_id"], "doc_type": "judgment",
                        "header": f"Judgment {j['judgment_id']} ({j['court']}, {j.get('year') or 'n.d.'})",
                        "title": j.get("case_title", ""), "court": j["court"], "year": j.get("year", ""),
                        "date_decided": j.get("date_decided", ""), "case_type": j.get("case_type", ""),
                        "legal_area": j.get("legal_area", ""), "citation": j.get("citation", ""),
                        "source_url": j.get("source_url", "")}
                parts = window(units(text, a.target), a.target, a.overlap, a.min_words)
                emit(f, stats, base, parts)
    report(a, stats, skipped, out_path, time.time() - t0)


def report(a, stats, skipped, out_path, secs):
    lines = ["RAG chunks (scripts/14_chunk_corpus.py)", "=" * 40,
             f"settings: target {a.target} words (~{int(a.target * TOK_PER_WORD)} tokens), overlap {a.overlap}, "
             f"max single-chunk {a.max_words}, min {a.min_words}",
             f"output: {os.path.relpath(out_path, ROOT)}  ({os.path.getsize(out_path) / 1e6:.0f} MB)  in {secs:.0f} s", ""]
    total = 0
    for t, xs in stats.items():
        if not xs:
            continue
        total += len(xs)
        q = statistics.quantiles(xs, n=20) if len(xs) > 1 else [xs[0]] * 19
        lines.append(f"{t:13s} chunks {len(xs):7d}   words: median {statistics.median(xs):.0f}, "
                     f"p5 {q[0]:.0f}, p95 {q[18]:.0f}, max {max(xs)}   "
                     f"(max ~{int(max(xs) * TOK_PER_WORD)} tokens)")
    lines += [f"{'total':13s} chunks {total:7d}", "", f"skipped: {dict(skipped)}", ""]
    # samples: one per type + a middle judgment chunk
    want = {"statute": 1, "constitution": 1, "schedule": 1, "judgment": 3}
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if want.get(r["doc_type"], 0) and (r["doc_type"] != "judgment" or r["part"] in (1, 2, r["n_parts"])):
                want[r["doc_type"]] -= 1
                lines += [f"--- {r['chunk_id']}  ({r['n_words']} words, part {r['part']}/{r['n_parts']})",
                          f"[1] {r['header']}:", r["text"][:700] + (" ..." if len(r["text"]) > 700 else ""), ""]
            if not any(want.values()):
                break
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "logs", "chunk_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=300, help="words per judgment window (default 300 ~ 435 tokens)")
    ap.add_argument("--overlap", type=int, default=40, help="words shared by consecutive judgment windows")
    ap.add_argument("--max-words", type=int, default=450, help="statute/Article longer than this is split")
    ap.add_argument("--min-words", type=int, default=60, help="smaller tail is merged into the previous chunk")
    ap.add_argument("--limit", type=int, default=0, help="only the first N judgments (testing)")
    run(ap.parse_args())
