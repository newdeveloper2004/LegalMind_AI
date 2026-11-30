"""Judge-simulation data, step 1: prompts that ask Qwen to extract a structured ruling from each judgment.

Why: the judge simulator (Module 2) must learn "case facts + retrieved precedents -> five-part ruling" (findings of
fact, applicable law, reasoning, verdict, remedy). The rule-based judgment fields cannot supply those answers
(court_analysis empty in 56%, remedy_granted in 40%, verdict agrees with an AI reading only ~62% of the time), so an
LLM reads each judgment once and writes them. The facts summary is written from the OPENING part only, so it can be
used later as the simulator's input without revealing the outcome.

Input : output/court_judgments/cleaned_judgments.jsonl, output/finetune/phase2/{val,test}_meta.jsonl
Output: output/qa/ruling_prompts.jsonl        (default 4,000 judgments)
        output/qa/ruling_prompts_pilot.jsonl  (50 of them, stratified by court)
Run the prompts on Kaggle with notebooks/paklex_qa_runner.py (MODE = "rulings_pilot" / "rulings" in the notebook).
Judgments in the Phase 2 validation/test splits are always included, so the judge-sim set can keep the same split.
"""

import argparse
import importlib.util
import json
import os
import random
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")

_spec = importlib.util.spec_from_file_location("qa07", os.path.join(ROOT, "scripts", "07_prepare_qa_sources.py"))
_qa07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_qa07)
judgment_body = _qa07.judgment_body          # skips the cause-title header (judges, advocates, dates)

HEAD_WORDS, TAIL_WORDS = 750, 600            # opening part (facts, arguments) and final part (decision)
VERDICTS = ["Appeal Allowed", "Appeal Dismissed", "Petition Accepted", "Petition Dismissed", "Case Remanded",
            "Acquitted", "Convicted", "Order Modified", "Disposed With Directions"]

SYSTEM = ("You are a careful Pakistani legal analyst. You read one court judgment and record its ruling faithfully, "
          "using only the text given. You never add facts, laws or cases that are not in the text. "
          "You reply with one JSON object and nothing else.")

USER = """JUDGMENT {jid} ({court}, {year})

OPENING PART (facts and arguments):
<<<
{head}
>>>

FINAL PART (the court's decision):
<<<
{tail}
>>>

Return ONE JSON object with exactly these keys:
- "facts": 80-150 words. A neutral summary of the dispute: who the parties are, what happened, what each side claims, and how the case reached this court. Write it ONLY from the OPENING PART. Decisions of lower courts or authorities may be mentioned as history, but do NOT reveal what THIS court decided or thought.
- "findings_of_fact": 2-4 sentences: the facts THIS court accepted or found proved.
- "applicable_law": a list of the statutory provisions the court relied on, named as in the judgment, e.g. "Section 497, Code of Criminal Procedure 1898" or "Article 199, Constitution of Pakistan". Use [] if none is named in the text above.
- "reasoning": 3-6 sentences explaining why the court decided as it did, in the court's own logic.
- "verdict": exactly one of: {verdicts}. Rules: if an accused is acquitted or the conviction is set aside, use "Acquitted" (not "Appeal Allowed"); bail granted = "Petition Accepted"; bail refused = "Petition Dismissed"; partly allowed or sentence reduced = "Order Modified"; a matter sent back to a lower court or authority for a fresh decision = "Case Remanded"; a petition or appeal "disposed of" with directions or observations, without deciding for either side, = "Disposed With Directions". If several appeals or petitions are decided together, give the verdict of the main one and describe the others in "remedy".
- "remedy": 1-2 sentences on what the court ordered (e.g. bail granted on surety, order set aside, matter sent back). Write "No further order" if nothing beyond the verdict.
- "key_holding": one sentence stating the legal principle the court applied, usable as a precedent.

If the text is not a judgment or the outcome cannot be determined from it, return {{"skip": true, "reason": "..."}}."""


def excerpt(text):
    body = judgment_body(text)
    w = body.split()
    if len(w) <= HEAD_WORDS + TAIL_WORDS:
        cut = int(len(w) * 0.55)
        return " ".join(w[:cut]), " ".join(w[cut:])
    return " ".join(w[:HEAD_WORDS]), " ".join(w[-TAIL_WORDS:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--pilot", type=int, default=50)
    ap.add_argument("--min-words", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    # Phase 2 split of each judgment (validation/test judgments must stay out of judge-sim training)
    split_of = {}
    for split in ("val", "test"):
        path = os.path.join(OUT, "finetune", "phase2", f"{split}_meta.jsonl")
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                m = json.loads(line)
                if m.get("source_type") == "judgment":
                    for s in m["source_ids"]:
                        split_of[s] = split

    pool, skipped = [], Counter()
    for line in open(os.path.join(OUT, "court_judgments", "cleaned_judgments.jsonl"), encoding="utf-8"):
        j = json.loads(line)
        if j.get("language") != "English":
            skipped["not English"] += 1
        elif j.get("is_scanned_pdf"):
            skipped["scanned"] += 1
        elif (j.get("word_count") or 0) < a.min_words:
            skipped[f"under {a.min_words} words"] += 1
        else:
            pool.append(j)

    must = [j for j in pool if j["judgment_id"] in split_of]
    rest = [j for j in pool if j["judgment_id"] not in split_of]
    rnd.shuffle(rest)
    # fill up to n, spreading across courts in proportion to what is available (all of a small court if it fits)
    by_court = defaultdict(list)
    for j in rest:
        by_court[j["court"]].append(j)
    need = max(0, a.n - len(must))
    total = sum(len(v) for v in by_court.values())
    chosen = list(must)
    for court, js in by_court.items():
        chosen += js[:round(need * len(js) / total)]
    chosen = chosen[:a.n]

    prompts = []
    for j in chosen:
        head, tail = excerpt(j.get("full_text", ""))
        user = USER.format(jid=j["judgment_id"], court=j["court"], year=j.get("year") or "n.d.",
                           head=head, tail=tail, verdicts=", ".join(f'"{v}"' for v in VERDICTS))
        prompts.append({
            "prompt_id": "R-" + j["judgment_id"], "qa_type": "ruling", "agent": "judicial_simulation",
            "language": "English", "legal_area": j.get("legal_area", ""), "source_type": "judgment",
            "source_ids": [j["judgment_id"]], "cite": [],  # the excerpt lives only in messages (file size)
            "meta": {"court": j["court"], "year": j.get("year"), "case_type": j.get("case_type"),
                     "rule_verdict": j.get("verdict"), "phase2_split": split_of.get(j["judgment_id"], "train"),
                     "head_words": len(head.split()), "tail_words": len(tail.split())},
            "max_tokens": 900,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]})

    rnd.shuffle(prompts)
    # pilot: stratified by court, so the review sees every court
    pil, per = [], defaultdict(int)
    courts = sorted({p["meta"]["court"] for p in prompts})
    for p in prompts:
        c = p["meta"]["court"]
        if per[c] < max(1, a.pilot // len(courts)) and len(pil) < a.pilot:
            pil.append(p)
            per[c] += 1
    for p in prompts:
        if len(pil) >= a.pilot:
            break
        if p not in pil:
            pil.append(p)

    os.makedirs(os.path.join(OUT, "qa"), exist_ok=True)
    for name, rows in (("ruling_prompts.jsonl", prompts), ("ruling_prompts_pilot.jsonl", pil)):
        with open(os.path.join(OUT, "qa", name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    words = [len(p["messages"][1]["content"].split()) for p in prompts]
    print(f"eligible judgments: {len(pool)}   left out: {dict(skipped)}")
    print(f"prompts: {len(prompts)}   pilot: {len(pil)}")
    print("by court:", dict(Counter(p["meta"]["court"] for p in prompts)))
    print("by Phase 2 split:", dict(Counter(p["meta"]["phase2_split"] for p in prompts)))
    print("pilot by court:", dict(Counter(p["meta"]["court"] for p in pil)))
    print(f"prompt words: mean {sum(words) / len(words):.0f}, max {max(words)} "
          f"(~{max(words) * 1.4:.0f} tokens + 900 output; model context 4,096)")


if __name__ == "__main__":
    main()
