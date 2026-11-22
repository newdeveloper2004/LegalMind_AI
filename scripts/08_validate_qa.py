"""PakLex Q&A, Plan 1 Step 4: automatic quality checks -> the final Q&A file.

Inputs (defaults, from the PakLex folder):
  output/qa/template_qa.jsonl          script-made pairs (types 1-3)
  output/qa/prompts.jsonl              the prompts sent to the model (types 4-7)
  output/qa/generations_qwen14.jsonl   model outputs downloaded from Kaggle
  output/qa/judgments_qwen14.jsonl     AI-judge scores (optional; without it rule 6 is skipped)

A pair is deleted if (PLAN.md, Step 4):
  1. broken JSON, empty, too short, cut off, or the model skipped the prompt
  2. it names a Section/Article that is neither the cited provision nor in its source text
  3. it states numbers (fines, years, days ...) that are not in the source, or (English) its words barely
     overlap the source: signs of invented law
  4. wrong language: Urdu script, English/Roman Urdu mismatch, Hindi words, repetition loops, invalid labels
  5. it duplicates or nearly duplicates another pair
  6. AI-judge score below 4 (generated pairs and template legal_issue pairs)

Outputs:
  output/qa/qa_pairs.jsonl              the final sub-dataset
  output/qa/review_sample.md            100 random kept pairs for the team to read against their sources
  output/logs/qa_validation_report.txt  kept / deleted / reasons
  output/logs/invalid_qa.jsonl          every deleted pair with its reasons
"""

import argparse
import importlib.util
import json
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QA = os.path.join(ROOT, "output", "qa")
LOGS = os.path.join(ROOT, "output", "logs")


def load_runner():
    """The Kaggle runner's checks (language, Hindi words, repetition, labels, citation) so both agree."""
    path = os.path.join(ROOT, "notebooks", "paklex_qa_runner.py")
    spec = importlib.util.spec_from_file_location("paklex_qa_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load_runner()

STOP = set("""
the a an and or of to in on for by with as at from is are was were be been being this that these those it its
which who whom whose what when where why how any all such other shall may must can will would should could not
no nor if than then there their them they he she his her him you your yours we our us i my me also only under
upon into onto within without about after before between during against because so do does did done has have
had having more most less least some same each every either neither both one two section sections article
articles act ordinance code law laws according provision provisions pakistan court lawyer consult advice
specific case cases situation means mean important however person persons someone
""".split())
ADVICE_WORDS = {"lawyer", "advocate", "consult", "legal", "advice", "specific", "situation", "help", "rights"}

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_words(n):
    """English words for 0 <= n < 10**9 ('two hundred', 'twenty-four', 'one million')."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    for unit, word in ((10 ** 6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= unit:
            head, rest = divmod(n, unit)
            return f"{num_words(head)} {word}" + ("" if rest == 0 else " " + num_words(rest))
    return str(n)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def tokens(s):
    return re.findall(r"[a-z]+", (s or "").lower())


def numbers_in(text):
    """Integers written with digits ('1,000', '24', '2019'); ignores section-style '(1)' list markers."""
    out = set()
    for m in re.finditer(r"(?<![\w(])(\d{1,3}(?:,\d{3})+|\d+)(?![\w)])", text or ""):
        out.add(int(m.group(1).replace(",", "")))
    return out


def number_supported(n, source_low, source_nums):
    if n in source_nums or n <= 1:
        return True
    w = num_words(n)
    return w in source_low or w.replace("-", " ") in source_low or w.replace("-", "") in source_low


def provision_numbers(text):
    """('section', '436') pairs named in a text: 'Section 436', 'Article 25A', 'section 5 and 7'."""
    return {(m.group(1).lower().rstrip("s"), m.group(2).upper())
            for m in re.finditer(r"\b(Sections?|Articles?)\s+(\d+[A-Za-z]?(?:-[A-Za-z])?)", text or "", re.I)}


def foreign_provisions(answer, prompt):
    """Section/Article numbers in the answer that are neither cited nor present in the source text."""
    allowed = set()
    for c in prompt.get("cite") or []:
        allowed |= provision_numbers(c)
    # same shape as provision_numbers ('249-A', '489-F', '25A'), so hyphenated provisions match the source
    src_nums = {m.upper() for m in re.findall(r"\b(\d+[A-Za-z]?(?:-[A-Za-z])?)\b", prompt.get("source_text") or "")}
    bad = []
    for kind, num in provision_numbers(answer):
        if (kind, num) in allowed or num in src_nums:
            continue
        bad.append(f"{kind} {num}")
    return bad


def overlap(answer, question, source):
    """Share of the answer's content words that occur in the source (English only)."""
    src = set(tokens(source))
    q = set(tokens(question))
    words = [w for w in tokens(answer) if len(w) >= 4 and w not in STOP and w not in ADVICE_WORDS and w not in q]
    if len(words) < 5:
        return 1.0
    return sum(1 for w in words if w in src or w.rstrip("s") in src or w + "s" in src) / len(words)


def read_jsonl(path):
    return R.read_jsonl(path)


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


# =========================================================================== checks
def check_generated(g, p, a):
    """Reasons a generated pair must be deleted (empty list = keep)."""
    parsed = R.parse_json(g.get("raw")) if g.get("raw") else g.get("parsed")
    if parsed is None:
        return ["1_json"], None
    if parsed.get("skip"):
        return ["1_model_skipped"], parsed
    q, ans = str(parsed.get("question") or "").strip(), str(parsed.get("answer") or "").strip()
    reasons = []
    if not q or not ans:
        return ["1_empty"], parsed
    if len(q.split()) < 4 or len(ans.split()) < a.min_answer_words:
        reasons.append("1_too_short")
    for prob in R.quality_problems(p, parsed, g.get("finish_reason")):
        reasons.append({"cut_off": "1_cut_off", "too_short": "1_too_short", "no_citation": "2_no_citation",
                        "json": "1_json", "empty": "1_empty"}.get(prob, "4_" + prob))
    if foreign_provisions(ans, p):
        reasons.append("2_unknown_provision")
    # numbers may come from the source, the citation, or the question itself (a citizen's facts, the contract
    # clause the model wrote); unicode hyphens ('twenty‐four') are normalised before matching number words
    src_low = re.sub(r"[‐-―−]", "-", ((p.get("source_text") or "") + " " + q).lower())
    src_nums = numbers_in(p.get("source_text")) | numbers_in(" ".join(p.get("cite") or [])) | numbers_in(q)
    if any(not number_supported(n, src_low, src_nums) for n in numbers_in(ans)):
        reasons.append("3_number_not_in_source")
    if a.min_overlap > 0 and p["language"] == "English" and p["qa_type"] != "judicial_reasoning" and \
            overlap(ans, q, p.get("source_text")) < a.min_overlap:
        reasons.append("3_low_source_overlap")
    return sorted(set(reasons)), parsed


def generated_record(g, p, parsed):
    cites = [c for c in (parsed.get("citations") or []) if isinstance(c, str) and c.strip()]
    cites = [c for c in cites if not foreign_provisions(c, p)] or list(p.get("cite") or [])
    rec = {
        "qa_id": "QA-" + p["prompt_id"].split("-", 1)[1],
        "qa_type": p["qa_type"], "agent": p["agent"],
        "question": str(parsed["question"]).strip(), "answer": str(parsed["answer"]).strip(),
        "language": p["language"], "legal_area": p.get("legal_area", ""),
        "source_type": p["source_type"], "source_ids": p["source_ids"], "source_text": p["source_text"],
        "citations_in_answer": cites, "generation_method": "llm", "generator_model": g.get("model", ""),
        "judge_score": None,
    }
    label = parsed.get("verdict") if p["qa_type"] == "contract_analysis" else \
        parsed.get("decision") if p["qa_type"] == "judicial_reasoning" else None
    if label:
        rec["label"] = label
    return rec


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", default=os.path.join(QA, "template_qa.jsonl"))
    ap.add_argument("--prompts", default=os.path.join(QA, "prompts.jsonl"))
    ap.add_argument("--generations", default=os.path.join(QA, "generations_qwen14.jsonl"))
    ap.add_argument("--judgments", default=os.path.join(QA, "judgments_qwen14.jsonl"))
    ap.add_argument("--out", default=os.path.join(QA, "qa_pairs.jsonl"))
    ap.add_argument("--report", default=os.path.join(LOGS, "qa_validation_report.txt"))
    ap.add_argument("--invalid", default=os.path.join(LOGS, "invalid_qa.jsonl"))
    ap.add_argument("--sample", default=os.path.join(QA, "review_sample.md"))
    ap.add_argument("--min-judge", type=int, default=4)
    # word overlap with the source punished good paraphrases (checked on the full run: rejected pairs at
    # 0.05-0.2 overlap were correct plain-language answers), so it is off by default; the AI judge checks support
    ap.add_argument("--min-overlap", type=float, default=0.0)
    ap.add_argument("--min-answer-words", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    prompts = {p["prompt_id"]: p for p in read_jsonl(a.prompts)}
    gens = read_jsonl(a.generations)
    template = read_jsonl(a.template)
    judged = {}
    for j in read_jsonl(a.judgments):
        judged[j["item_id"]] = j
    use_judge = bool(judged)

    kept, deleted = [], []
    why = Counter()
    why_by_type = defaultdict(Counter)

    def reject(rec, reasons):
        deleted.append({**rec, "reasons": reasons})
        for r in reasons:
            why[r] += 1
            why_by_type[rec["qa_type"]][r] += 1

    # ---- template pairs (types 1-3): correct by construction; legal_issue needs the judge
    for r in template:
        rec = dict(r)
        if r["qa_type"] == "legal_issue" and use_judge:
            j = judged.get(r["qa_id"])
            rec["judge_score"] = j.get("score") if j else None
            if rec["judge_score"] is None:
                reject(rec, ["6_not_judged"])
                continue
            if rec["judge_score"] < a.min_judge:
                reject(rec, ["6_judge_below_%d" % a.min_judge])
                continue
        kept.append(rec)

    # ---- generated pairs (types 4-7)
    seen_prompts = set()
    for g in gens:
        p = prompts.get(g.get("prompt_id"))
        if not p or g["prompt_id"] in seen_prompts:
            continue
        seen_prompts.add(g["prompt_id"])
        reasons, parsed = check_generated(g, p, a)
        base = {"qa_id": "QA-" + p["prompt_id"].split("-", 1)[1], "qa_type": p["qa_type"],
                "language": p["language"], "source_ids": p["source_ids"]}
        if reasons:
            reject({**base, "raw": (g.get("raw") or "")[:2000]}, reasons)
            continue
        rec = generated_record(g, p, parsed)
        if use_judge:
            j = judged.get(p["prompt_id"])
            rec["judge_score"] = j.get("score") if j else None
            if rec["judge_score"] is None:
                reject(rec, ["6_not_judged"])
                continue
            if rec["judge_score"] < a.min_judge:
                reject({**rec, "judge_reason": j.get("reason", "")}, ["6_judge_below_%d" % a.min_judge])
                continue
        kept.append(rec)

    # ---- rule 5: duplicates (exact question text anywhere; near-duplicates on the same source)
    final, seen_q, by_source = [], set(), defaultdict(list)
    for rec in kept:
        nq = norm(rec["question"])
        if nq in seen_q:
            reject(rec, ["5_duplicate_question"])
            continue
        toks = set(tokens(rec["question"] + " " + rec["answer"]))
        key = "|".join(rec["source_ids"]) + "|" + rec["qa_type"]
        if rec["generation_method"] == "llm" and any(jaccard(toks, t) >= 0.8 for t in by_source[key]):
            reject(rec, ["5_near_duplicate"])
            continue
        seen_q.add(nq)
        by_source[key].append(toks)
        final.append(rec)

    # ---- write outputs
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for rec in final:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(a.invalid, "w", encoding="utf-8") as f:
        for rec in deleted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rnd = random.Random(a.seed)
    sample = rnd.sample(final, min(100, len(final)))
    md = ["# PakLex Q&A: review sample (100 random kept pairs)", "",
          "Read each pair against its source. Mark problems in the last line of each block.", ""]
    for i, rec in enumerate(sample, 1):
        md += [f"## {i}. {rec['qa_id']} · {rec['qa_type']} · {rec['language']} · judge {rec.get('judge_score')}",
               f"**Source:** {', '.join(rec['source_ids'])}", "",
               "<details><summary>source text</summary>", "", rec["source_text"][:3000], "", "</details>", "",
               f"- **Q:** {rec['question']}", f"- **A:** {rec['answer']}"
               + (f"\n- **label:** {rec['label']}" if rec.get("label") else ""), "",
               "Reviewer verdict: ☐ correct ☐ partly ☐ wrong — note:", "", "---"]
    with open(a.sample, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # ---- report
    def table(counter):
        return "\n".join(f"  {k:28s} {v:6d}" for k, v in sorted(counter.items(), key=lambda x: -x[1]))

    n_in = len(template) + len(seen_prompts)
    by_type_kept = Counter(r["qa_type"] for r in final)
    by_type_in = Counter(r["qa_type"] for r in template) + Counter(prompts[i]["qa_type"] for i in seen_prompts)
    lines = [
        "PakLex Q&A validation report (Plan 1, Step 4)", "=" * 50,
        f"template pairs read:   {len(template)}",
        f"generated pairs read:  {len(seen_prompts)} (of {len(prompts)} prompts)",
        f"AI-judge scores:       {'used, keep score >= %d' % a.min_judge if use_judge else 'NOT FOUND, rule 6 skipped'}"
        f" ({len(judged)} scores)", "",
        f"KEPT:    {len(final)}", f"DELETED: {len(deleted)}  ({len(deleted) / max(1, n_in):.0%})", "",
        "Kept / input by type:",
        "\n".join(f"  {t:20s} {by_type_kept[t]:6d} / {by_type_in[t]:6d}" for t in sorted(by_type_in)), "",
        "Kept by language:", table(Counter(r["language"] for r in final)), "",
        "Kept by agent:", table(Counter(r["agent"] for r in final)), "",
        "Kept by source type:", table(Counter(r["source_type"] for r in final)), "",
        "Kept by generation method:", table(Counter(r["generation_method"] for r in final)), "",
        "Deletion reasons (a pair can have several; the number is the PLAN.md rule):", table(why), "",
        "Deletion reasons by type:",
    ]
    for t, c in sorted(why_by_type.items()):
        lines.append(f" {t}:")
        lines.append(table(c))
    if use_judge:
        lines += ["", "Judge score distribution (all judged items):",
                  table(Counter(str(j.get("score")) for j in judged.values()))]
    lines += ["", f"Final file: {a.out}", f"Deleted pairs: {a.invalid}", f"Review sample: {a.sample}"]
    report = "\n".join(lines)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
