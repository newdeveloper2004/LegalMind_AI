"""Builds eval/gold_set.csv for hand labelling. Ratings are NOT shown, so your labels are not influenced by the models.
Run: python eval/make_gold_template.py [N=100]   (after pipeline stage1 has run)"""
import sys, os, json, glob, csv, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
random.seed(7)
pool = {"Critical": [], "Warning": [], "Safe": []}
for f in sorted(glob.glob(os.path.join(ROOT, "reports", "*.stage1.json"))):
    st = json.load(open(f, encoding="utf-8"))
    if st["doc_id"].startswith("sample_"): pass
    for c in st["clauses"]:
        pool[c["rules"]["rating"]].append((st["doc_id"], c["clause_id"], c["heading"], c["text"]))
share = {"Critical": 0.30, "Warning": 0.35, "Safe": 0.35}
rows = []
for k, v in pool.items():
    random.shuffle(v); rows += v[:round(N * share[k])]
rest = [x for v in pool.values() for x in v if x not in rows]; random.shuffle(rest)
rows += rest[:max(0, N - len(rows))]; random.shuffle(rows)
out = os.path.join(ROOT, "eval", "gold_set.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["doc_id", "clause_id", "heading", "text", "gold_risk", "notes"])
    for r in rows[:N]: w.writerow([*r, "", ""])
print(f"wrote {out} with {len(rows[:N])} clauses. Fill gold_risk with Critical, Warning or Safe (use the rubric in the plan).")
