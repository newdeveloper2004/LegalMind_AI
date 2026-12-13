"""Usage: python ingest/run_ingest.py contracts/raw data/clauses"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(__file__))
from parse_pdf import extract_lines
from segment import segment

def ingest(pdf, out_dir):
    ex = extract_lines(pdf)
    doc_id = os.path.splitext(os.path.basename(pdf))[0]
    if ex["scanned"]:
        print(f"[SCANNED] {doc_id}: no text layer found - OCR is out of scope; use a text-based PDF"); return None
    clauses, dropped = segment(ex)
    assess = [c for c in clauses if c["kind"] == "clause"]
    rec = {"doc_id": doc_id, "file": os.path.basename(pdf), "n_pages": len(ex["pages"]),
           "page_sizes": [[p["width"], p["height"]] for p in ex["pages"]],
           "removed_header_footer_lines": ex["removed"], "dropped_short": dropped, "clauses": clauses}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rec, open(os.path.join(out_dir, doc_id + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    w = [c["n_words"] for c in assess] or [0]
    flag = " <-- check" if len(assess) < 5 or len(assess) > 150 or max(w) > 320 else ""
    print(f"{doc_id:28s} pages={rec['n_pages']:2d} clauses={len(assess):3d} (+{len(clauses)-len(assess)} non-assessed) "
          f"words avg={sum(w)//len(w)} max={max(w)} header/footer removed={ex['removed']} short dropped={dropped}{flag}")
    return rec

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    for pdf in sorted(glob.glob(os.path.join(src, "*.pdf"))):
        ingest(pdf, out)
