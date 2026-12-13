"""Usage: python ingest/debug_boxes.py contracts/raw/sample_tenancy.pdf data/clauses/sample_tenancy.json
Writes data/debug/<doc>_p<N>.png with every clause box drawn, to check heatmap alignment."""
import sys, os, json
try:
    import pymupdf as fitz
except ImportError:
    import fitz
pdf, js = sys.argv[1], sys.argv[2]
rec = json.load(open(js, encoding="utf-8")); doc = fitz.open(pdf)
cols = [(1, 0, 0), (1, .55, 0), (0, .6, 0), (0, .3, 1), (.6, 0, .8)]
for i, c in enumerate(rec["clauses"]):
    for b in c["boxes"]:
        pg = doc[b["page"] - 1]; r = fitz.Rect(*b["bbox"])
        pg.draw_rect(r, color=cols[i % 5], fill=cols[i % 5], fill_opacity=0.18, width=0.8)
        pg.insert_text((r.x0 + 1, r.y0 - 1), c["clause_id"], fontsize=6, color=cols[i % 5])
os.makedirs("data/debug", exist_ok=True)
for n, pg in enumerate(doc, 1):
    pg.get_pixmap(dpi=90).save(f"data/debug/{rec['doc_id']}_p{n}.png")
print("wrote data/debug/*.png")
