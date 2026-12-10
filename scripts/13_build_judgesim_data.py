"""Judge-simulation data, step 2: extracted rulings -> chat examples for Phase 2 fine-tuning (Module 2).

Each example matches the scope's Judge Simulator at run time:
  input : the case FACTS (written from the judgment's opening part only, so the outcome is not revealed)
          + 5 retrieved PRECEDENTS (other judgments' key holdings, verdicts and laws; BM25 over facts and holdings)
          + the RELEVANT LAW (text of the provisions named in the ruling, looked up in the statute corpus)
  output: Findings of fact / Applicable law / Reasoning / Verdict / Remedy
Precedents always come from training-split judgments and never include the case itself; the split of each judgment
is the one it already has in Phase 2, so no validation/test judgment leaks into training.

Input : output/qa/rulings_qwen14.jsonl (Kaggle output of scripts/10_*), output/qa/ruling_prompts.jsonl,
        output/statutes/all_statutes.csv
Output: output/finetune/judgesim/{train,val,test}.jsonl + *_meta.jsonl, output/logs/judgesim_data_report.txt
"""

import argparse
import importlib.util
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
_spec = importlib.util.spec_from_file_location("runner", os.path.join(ROOT, "notebooks", "paklex_qa_runner.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

SYSTEM = ("You are LegalMind's judge simulator for Pakistani courts. From the case facts, the precedents and the law "
          "provided, write a structured ruling with five sections: Findings of fact, Applicable law, Reasoning, "
          "Verdict, Remedy. Rely only on the material provided: cite no case, section or Article that is not in it. "
          "This is a simulation for legal information, not a real judgment.")
STOP = set("the a an and or of to in on for by with as at from is are was were be been this that these those it its "
           "he she his her they their which who whom under section article act court petitioner respondent case".split())
ABBR = {"ppc": "Pakistan Penal Code", "crpc": "Code of Criminal Procedure", "cpc": "Code of Civil Procedure",
        "qso": "Qanun-e-Shahadat", "constitution": "Constitution"}


def toks(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w not in STOP and len(w) > 2]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(d) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for d in self.docs for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, query, k, exclude):
        q = set(query)
        scores = []
        for i, d in enumerate(self.docs):
            if i in exclude:
                continue
            s = 0.0
            for w in q:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


def statute_lookup():
    st = pd.read_csv(os.path.join(OUT, "statutes", "all_statutes.csv"), encoding="utf-8-sig", dtype=str).fillna("")
    ca = pd.read_csv(os.path.join(OUT, "constitution", "constitution_articles.csv"), encoding="utf-8-sig",
                     dtype=str).fillna("")
    by_num = defaultdict(list)
    for r in st.itertuples():
        by_num[r.section_number.strip().upper()].append((r.act_name, f"Section {r.section_number}, {r.act_name}",
                                                         r.section_text))
    arts = {r.article_number.strip().upper(): (f"Article {r.article_number}, Constitution of Pakistan 1973",
                                               r.article_text) for r in ca.itertuples()}

    def find(provision):
        p = str(provision)
        m = re.search(r"\b(\d+[A-Za-z]?(?:-[A-Za-z])?)\b", p)
        if not m:
            return None
        num = m.group(1).upper()
        if re.search(r"\barticle\b|constitution", p, re.I) and num in arts:
            return arts[num]
        low = p.lower()
        for ab, full in ABBR.items():
            if re.search(rf"\b{ab}\b", low):
                low += " " + full.lower()
        best, score = None, 0
        for act, head, text in by_num.get(num, []):
            words = set(toks(act))
            s = len(words & set(toks(low)))
            if s > score:
                best, score = (head, text), s
        return best if score >= 2 else None
    return find


def words(t, n):
    w = str(t).split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def law_list(r):
    law = r.get("applicable_law")
    return [str(x) for x in law] if isinstance(law, list) else ([str(law)] if law else [])


def apply_reviewed_outcome(example, metadata, review):
    """Render scoped decisions in the existing five-section ruling format."""
    answer = example["messages"][-1]["content"]
    prefix, separator, _ = answer.rpartition("\n\nVerdict: ")
    if not separator:
        raise ValueError(f"Missing verdict section for {metadata['judgment_id']}")
    if "reasoning" in review:
        prefix = prefix.split("\n\nReasoning: ", 1)[0] + "\n\nReasoning: " + review["reasoning"]
    outcomes = review["outcomes"]
    remedy = " ".join(
        f"{item['proceeding']} ({item['scope']}), {item['disposition']}: {item['remedy']}"
        for item in outcomes
    )
    answer = f"{prefix}\n\nVerdict: {review['verdict']}\n\nRemedy: {remedy}"
    example["messages"][-1]["content"] = answer
    metadata.update(verdict=review["verdict"], outcomes=outcomes)
    if "remedy_evidence" in review:
        metadata["remedy_evidence"] = review["remedy_evidence"]
    user = example["messages"][-2]["content"]
    metadata["est_tokens"] = int((len(user.split()) + len(answer.split()) + 80) * 1.4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rulings", default=os.path.join(OUT, "qa", "rulings_qwen14.jsonl"))
    ap.add_argument("--prompts", default=os.path.join(OUT, "qa", "ruling_prompts.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(OUT, "finetune", "judgesim"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    with open(os.path.join(os.path.dirname(__file__), "judgesim_reviewed_outcomes.json"), encoding="utf-8") as f:
        reviews = json.load(f)
    with open(os.path.join(os.path.dirname(__file__), "judgesim_reviewed_training_outcomes.json"), encoding="utf-8") as f:
        train_reviews = json.load(f)
    with open(os.path.join(os.path.dirname(__file__), "judgesim_reviewed_validation_outcomes.json"), encoding="utf-8") as f:
        val_reviews = json.load(f)
    if val_reviews.keys() & (train_reviews.keys() | reviews.keys()) or reviews.keys() & train_reviews.keys():
        raise ValueError("Training and held-out annotations share a judgment")
    prompts = {p["prompt_id"]: p for p in R.read_jsonl(a.prompts)}
    kept, dropped = [], Counter()
    for g in R.read_jsonl(a.rulings):
        p = prompts.get(g["prompt_id"])
        if not p:
            continue
        r = R.parse_json(g.get("raw")) if g.get("raw") else g.get("parsed")
        probs = R.quality_problems(p, r, g.get("finish_reason"))
        if r is None or r.get("skip"):
            dropped["no ruling (json / skipped)"] += 1
        elif probs:
            dropped["failed checks: " + ",".join(probs)] += 1
        else:
            kept.append({"id": p["source_ids"][0], "split": p["meta"]["phase2_split"], "meta": p["meta"], "r": r})

    if any(k["id"] in reviews and k["split"] != "test" for k in kept):
        raise ValueError("A reviewed held-out judgment was assigned to a different split")
    if any(k["id"] in train_reviews and k["split"] != "train" for k in kept):
        raise ValueError("A reviewed training judgment was assigned to a different split")
    if any(k["id"] in val_reviews and k["split"] != "val" for k in kept):
        raise ValueError("A reviewed validation judgment was assigned to a different split")
    # precedent pool: training-split judgments only
    pool = [k for k in kept if k["split"] == "train"]
    pool_idx = {k["id"]: i for i, k in enumerate(pool)}
    bm = BM25([toks(k["r"]["facts"] + " " + k["r"]["key_holding"] + " " + " ".join(law_list(k["r"])) + " "
                    + str(k["meta"].get("case_type"))) for k in pool])
    find_law = statute_lookup()

    os.makedirs(a.out_dir, exist_ok=True)
    stats = defaultdict(Counter)
    law_found = Counter()
    files = {s: (open(os.path.join(a.out_dir, f"{s}.jsonl"), "w", encoding="utf-8"),
                 open(os.path.join(a.out_dir, f"{s}_meta.jsonl"), "w", encoding="utf-8")) for s in ("train", "val", "test")}
    for k in kept:
        r, meta = k["r"], k["meta"]
        exclude = {pool_idx[k["id"]]} if k["id"] in pool_idx else set()
        prec = [pool[i] for i in bm.top(toks(r["facts"] + " " + str(meta.get("case_type"))), a.k, exclude)]
        cards = []
        for n, pr in enumerate(prec, 1):
            m, pr_r = pr["meta"], pr["r"]
            laws = "; ".join(law_list(pr_r)[:3]) or "none named"
            cards.append(f"[P{n}] {m.get('court')}, {m.get('year')} ({pr['id']}). Held: {words(pr_r['key_holding'], 60)} "
                         f"Verdict: {pr_r['verdict']}. Law: {laws}.")
        laws = law_list(r)
        law_blocks = []
        for prov in laws[:4]:
            hit = find_law(prov)
            law_found["found" if hit else "not found"] += 1
            law_blocks.append(f"{hit[0]}: {words(hit[1], 150)}" if hit else f"{prov} (text not in the corpus)")
        user = (f"CASE FACTS:\n{r['facts']}\n\n"
                f"PRECEDENTS (retrieved):\n" + "\n".join(cards) + "\n\n"
                f"RELEVANT LAW:\n" + ("\n".join(law_blocks) if law_blocks else "None provided.") + "\n\n"
                "Write the ruling.")
        answer = (f"Findings of fact: {r['findings_of_fact']}\n\n"
                  f"Applicable law: {'; '.join(laws) if laws else 'No specific provision was relied on.'}\n\n"
                  f"Reasoning: {r['reasoning']}\n\n"
                  f"Verdict: {r['verdict']}\n\n"
                  f"Remedy: {r['remedy']}")
        ex = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                           {"role": "assistant", "content": answer}]}
        m = {"judgment_id": k["id"], "court": meta.get("court"), "case_type": meta.get("case_type"),
             "verdict": r["verdict"], "rule_verdict": meta.get("rule_verdict"),
             "applicable_law": laws, "precedents": [p["id"] for p in prec], "key_holding": r["key_holding"],
             "est_tokens": int((len(user.split()) + len(answer.split()) + 80) * 1.4)}
        review = val_reviews.get(k["id"]) or train_reviews.get(k["id"]) or reviews.get(k["id"]) or r.get("reviewed_outcome")
        if review:
            apply_reviewed_outcome(ex, m, review)
        f, fm = files[k["split"]]
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        fm.write(json.dumps(m, ensure_ascii=False) + "\n")
        stats[k["split"]][m["verdict"]] += 1
    for f, fm in files.values():
        f.close()
        fm.close()

    lines = ["Judge-simulation fine-tuning data", "=" * 40,
             f"rulings kept: {len(kept)}   dropped: {dict(dropped)}",
             f"precedent pool (training judgments): {len(pool)}",
             f"law text found in corpus: {dict(law_found)}"]
    for s in ("train", "val", "test"):
        lines.append(f"{s:5s} {sum(stats[s].values()):5d}  verdicts {dict(stats[s].most_common())}")
    report = "\n".join(lines)
    with open(os.path.join(OUT, "logs", "judgesim_data_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
