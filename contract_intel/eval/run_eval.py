"""Run: python eval/run_eval.py  (after labelling eval/gold_set.csv and running merge). Writes eval/results.md"""
import os, json, csv, glob, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CL = ["Critical", "Warning", "Safe"]
rep = {os.path.basename(f)[:-12]: json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(ROOT, "reports", "*.report.json"))}
idx = {(d, c["clause_id"]): c for d, r in rep.items() for c in r["clauses"]}
gold = [r for r in csv.DictReader(open(os.path.join(ROOT, "eval", "gold_set.csv"), encoding="utf-8")) if r["gold_risk"].strip() in CL]
print(f"{len(gold)} labelled gold clauses")

def f1_macro(y, p):
    fs = []
    for k in CL:
        tp = sum(a == k and b == k for a, b in zip(y, p)); fp = sum(a != k and b == k for a, b in zip(y, p)); fn = sum(a == k and b != k for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return sum(fs) / 3

lines = ["| Signal | Clauses scored | Accuracy | Macro F1 |", "|---|---|---|---|"]
for name, key in [("Rules only", "rules_risk"), ("Language model only", "llm_risk"), ("Final (more severe of the two)", "final_risk")]:
    y, p = [], []
    for g in gold:
        c = idx.get((g["doc_id"], g["clause_id"]))
        if c and c.get(key):
            y.append(g["gold_risk"].strip()); p.append(c[key])
    if y: lines.append(f"| {name} | {len(y)} | {sum(a == b for a, b in zip(y, p)) / len(y):.3f} | {f1_macro(y, p):.3f} |")
    else: lines.append(f"| {name} | 0 | n/a | n/a |")
both = [c for c in idx.values() if c["llm_risk"]]
agree = sum(c["llm_risk"] == c["rules_risk"] for c in both)
lines += ["", f"- Rules and language model agree on {agree}/{len(both)} clauses where both ran" + (f" ({agree/len(both):.0%})." if both else ".")]
ran = [c for c in idx.values() if c["llm"]["status"] != "not_run"]
if ran:
    ok = sum(c["llm"]["json_valid"] for c in ran); ver = sum(c["llm"]["status"] == "verified" for c in ran)
    lines += [f"- Valid JSON from the language model: {ok}/{len(ran)} ({ok/len(ran):.0%}).",
              f"- Answers that passed the quote and citation check: {ver}/{ok} ({ver/max(1,ok):.0%} of valid answers).",
              f"- Clauses flagged for review: {sum(c['needs_review'] for c in ran)}."]
lines += ["", "Confusion matrix for the final rating (rows = gold, columns = predicted):", "", "| gold \\ pred | Critical | Warning | Safe |", "|---|---|---|---|"]
for k in CL:
    row = collections.Counter(idx[(g["doc_id"], g["clause_id"])]["final_risk"] for g in gold if g["gold_risk"].strip() == k and (g["doc_id"], g["clause_id"]) in idx)
    lines.append(f"| {k} | " + " | ".join(str(row[x]) for x in CL) + " |")
lines += ["", f"Gold set size {len(gold)}: differences smaller than about {100*1.96*(0.25/max(1,len(gold)))**.5:.0f} points are within noise."]
open(os.path.join(ROOT, "eval", "results.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
