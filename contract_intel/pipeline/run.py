"""Pipeline runner. Run from the contract_intel folder.
  python pipeline/run.py stage1 <doc_id> [--model models/legalbert_clause_final] [--statutes <PakLex file>] [--llm selective|all]
  python pipeline/run.py merge  <doc_id>
  python pipeline/run.py all                       # stage1 + merge for every JSON in data/clauses
stage1 writes reports/<doc>.stage1.json, reports/<doc>.llm_in.jsonl and page images.
Run the LLM stage in Kaggle (assess/assessor_kaggle.ipynb), put reports/<doc>.llm_out.jsonl back, then run merge."""
import sys, os, json, glob, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for sub in ("rules", "rag", "models", "assess"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from rules import assess_clause, missing_clauses, SEV
from retrieve import build_index
from clause_type import ClauseTyper
from risk_classifier import RiskClassifier
from xgb_risk_score import XGBRiskScorer
from clause_relations import ClauseRelationAnalyzer
from prompt import build_messages, parse_json
from validator import validate
try:
    import pymupdf as fitz
except ImportError:
    import fitz

CLAUSES, RAW, REPORTS = (os.path.join(ROOT, p) for p in ("data/clauses", "contracts/raw", "reports"))
HIGH_RISK_TYPES = {"Indemnification", "Non-Compete", "Exclusivity", "Cap On Liability", "Liquidated Damages", "Terminations",
                   "Renewal Term", "Arbitration", "Jurisdictions", "Governing Law", "Modifications"}

def merge_risks(rules_risk, llm_risk=None, bert_risk=None):
    signals = [risk for risk in (rules_risk, llm_risk, bert_risk) if risk in SEV]
    if not signals:
        raise ValueError("At least one valid risk signal is required.")
    return max(signals, key=SEV.__getitem__), len(set(signals)) > 1

def _pick_llm(c, mode):
    if mode == "all": return True
    if c["rules"]["rating"] != "Safe" or c["type"]["type"] in HIGH_RISK_TYPES: return True
    return int(hashlib.md5(c["clause_id"].encode()).hexdigest(), 16) % 5 == 0       # about 20% of the rest

def render_pages(pdf, out_dir, dpi=110):
    os.makedirs(out_dir, exist_ok=True)
    for i, p in enumerate(fitz.open(pdf), 1):
        p.get_pixmap(dpi=dpi).save(os.path.join(out_dir, f"page_{i}.png"))

def stage1(doc_id, model_dir=None, statutes=None, llm_mode="selective", ix=None, typer=None, risk_typer=None):
    rec = json.load(open(os.path.join(CLAUSES, doc_id + ".json"), encoding="utf-8"))
    ix = ix or build_index(statutes)
    model_dir = model_dir or os.path.join(ROOT, "models", "legalbert_clause_final")
    typer = typer or ClauseTyper(model_dir)
    clauses = [c for c in rec["clauses"] if c["kind"] == "clause"]
    context = " ".join(
        c["text"] for c in rec["clauses"] if c["kind"] == "preamble"
    )
    risk_typer = risk_typer or RiskClassifier(os.path.join(ROOT, "models", "legalbert_risk"))
    types = typer.predict(clauses)
    risk_predictions = risk_typer.predict(clauses)
    sections, out = {}, []
    for c, t, risk_prediction in zip(clauses, types, risk_predictions):
        r = assess_clause(c["text"], c["heading"], context)
        hits = ix.search((c["heading"] + " " + c["text"])[:500], 3)
        for f in r["fired"]:
            if f["section_no"]:
                s = ix.find(f["act"], f["section_no"])
                if s and s["id"] not in {h["id"] for h in hits}: hits.append(s)
        for h in hits: sections[h["id"]] = {"act": h["act"], "section_no": h["section_no"], "text": h["text"]}
        out.append({**{k: c[k] for k in ("clause_id", "heading", "text", "page", "boxes", "n_words")},
                    "type": t, "rules": r, "risk_model": risk_prediction,
                    "retrieved": [h["id"] for h in hits[:5]]})
    for c in out: c["send_to_llm"] = _pick_llm(c, llm_mode)
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, doc_id + ".llm_in.jsonl"), "w", encoding="utf-8") as f:
        for c in out:
            if c["send_to_llm"]:
                secs = [{"id": i, **sections[i]} for i in c["retrieved"]]
                f.write(json.dumps({"clause_id": c["clause_id"], "messages": build_messages(c["text"], c["type"]["type"], secs)}, ensure_ascii=False) + "\n")
    st = {"doc_id": doc_id, "file": rec["file"], "n_pages": rec["n_pages"], "page_sizes": rec["page_sizes"],
          "clauses": out, "missing": missing_clauses(rec["clauses"]), "sections": sections}
    json.dump(st, open(os.path.join(REPORTS, doc_id + ".stage1.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pdf = os.path.join(RAW, rec["file"])
    if os.path.exists(pdf): render_pages(pdf, os.path.join(REPORTS, doc_id))
    n = sum(c["send_to_llm"] for c in out)
    print(f"stage1 {doc_id}: {len(out)} clauses, {n} queued for the LLM, rules: " +
          ", ".join(f"{k}={sum(c['rules']['rating']==k for c in out)}" for k in SEV))

def merge(doc_id):
    with open(
        os.path.join(REPORTS, doc_id + ".stage1.json"), encoding="utf-8"
    ) as source:
        st = json.load(source)
    llm = {}
    p = os.path.join(REPORTS, doc_id + ".llm_out.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as source:
            for line in source:
                r = json.loads(line); llm[r["clause_id"]] = r.get("raw", "")
    res = []
    for c in st["clauses"]:
        v = validate(c["text"], parse_json(llm.get(c["clause_id"], "")), c["retrieved"]) if c["clause_id"] in llm else \
            {"status": "not_run", "json_valid": False, "risk": None, "explanation": "", "quote": "", "citations": [],
             "safer_alternative": "", "quote_verified": False, "dropped_citations": []}
        rr = c["rules"]["rating"]; lr = v["risk"]
        risk_prediction = c.get("risk_model") or {}
        br = risk_prediction.get("risk")
        final, needs_review = merge_risks(rr, lr, br)
        alt = ""
        if final == "Critical":
            alt, alt_src = v["safer_alternative"], "llm"
            if not alt:
                alt_src = "rules"; alt = next((f["alternative"] for f in c["rules"]["fired"] if f["rating"] == "Critical"), "")
        else:
            alt_src = ""
        res.append({"clause_id": c["clause_id"], "heading": c["heading"], "text": c["text"], "page": c["page"], "boxes": c["boxes"],
                    "clause_type": c["type"], "rules_risk": rr, "rules_fired": c["rules"]["fired"],
                    "llm_risk": lr, "llm": {k: v[k] for k in ("explanation", "quote", "citations", "dropped_citations", "status", "json_valid")},
                    "bert_risk": br, "risk_model": risk_prediction,
                    "final_risk": final, "needs_review": needs_review,
                    "safer_alternative": alt, "safer_alternative_source": alt_src,
                    "alternative_missing": final == "Critical" and not alt,
                    "citation_details": [{"id": i, **st["sections"][i]} for i in v["citations"] if i in st["sections"]],
                    "rule_citations": [{"id": i, "label": f"{st['sections'][i]['act']} s.{st['sections'][i]['section_no']}"}
                                       for i in c["retrieved"] if i in st["sections"] and any(
                                           f["section_no"] == st["sections"][i]["section_no"]
                                           and f["act"].lower() in st["sections"][i]["act"].lower()
                                           for f in c["rules"]["fired"]
                                       )]})
    n = max(1, len(res)); C = sum(r["final_risk"] == "Critical" for r in res); W = sum(r["final_risk"] == "Warning" for r in res)
    score = min(100, round(100 * (C + 0.4 * W) / n) + min(20, 5 * len(st["missing"])))
    rep = {"doc_id": doc_id, "file": st["file"], "n_pages": st["n_pages"], "page_sizes": st["page_sizes"],
           "summary": {"clauses": len(res), "critical": C, "warning": W, "safe": len(res) - C - W, "risk_score": score,
                       "risk_score_model": "rules_formula",
                       "needs_review": sum(r["needs_review"] for r in res), "llm_run": bool(llm),
                       "risk_model_run": any(
                           (r.get("risk_model") or {}).get("status")
                           in {"ready", "low_confidence"}
                           for r in res
                       ),
                       "critical_without_alternative": sum(
                           r["alternative_missing"] for r in res
                       ),
                       "risk_score_formula": (
                           "min(100, round(100 * (Critical + 0.4 * Warning) / clauses) "
                           "+ min(20, 5 * missing_standard_clauses))"
                       ),
                       "missing_clauses": st["missing"]},
           "disclaimer": (
               "This analysis is for informational purposes only and does not "
               "constitute professional legal advice."
           ),
           "sections": st["sections"], "clauses": res}
    xgb_scorer = XGBRiskScorer.load_if_available(
        os.path.join(ROOT, "models", "xgb_risk_score")
    )
    if xgb_scorer:
        xgb_result = xgb_scorer.score_report(rep)
        rep["summary"]["rules_formula_score"] = score
        rep["summary"]["risk_score"] = xgb_result["risk_score"]
        rep["summary"]["risk_score_model"] = "xgboost"
        rep["summary"]["risk_score_formula"] = (
            "min(100, round(mean(100 * (P(Critical) + 0.4 * P(Warning)))) "
            "+ min(20, 5 * missing_standard_clauses))"
        )
        for clause in res:
            clause["xgb_risk"] = xgb_result["clauses"].get(clause["clause_id"])
    relation_analyzer = ClauseRelationAnalyzer.load_if_available(
        os.path.join(ROOT, "models", "sentence_bert"),
        os.path.join(ROOT, "models", "nli_contradiction"),
    )
    rep["summary"]["clause_relations_available"] = relation_analyzer is not None
    rep["clause_relations"] = (
        relation_analyzer.analyze(res) if relation_analyzer else []
    )
    with open(
        os.path.join(REPORTS, doc_id + ".report.json"),
        "w",
        encoding="utf-8",
    ) as destination:
        json.dump(rep, destination, indent=1, ensure_ascii=False)
    idx = sorted(os.path.basename(f)[:-12] for f in glob.glob(os.path.join(REPORTS, "*.report.json")))
    with open(os.path.join(REPORTS, "index.json"), "w", encoding="utf-8") as destination:
        json.dump(idx, destination)
    print(f"merge  {doc_id}: score={rep['summary']['risk_score']} critical={C} warning={W} review={rep['summary']['needs_review']} llm={'yes' if llm else 'no'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("doc", nargs="?")
    ap.add_argument("--model", default="models/legalbert_clause_final")
    ap.add_argument("--risk-model", default="models/legalbert_risk")
    ap.add_argument("--statutes"); ap.add_argument("--llm", default="selective")
    a = ap.parse_args()
    docs = [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(CLAUSES, "*.json")))] if a.cmd == "all" or not a.doc else [a.doc]
    if a.cmd in ("stage1", "all"):
        ix = build_index(a.statutes); typer = ClauseTyper(a.model); risk_typer = RiskClassifier(a.risk_model)
        for d in docs: stage1(d, a.model, a.statutes, a.llm, ix, typer, risk_typer)
    if a.cmd in ("merge", "all"):
        for d in docs: merge(d)
