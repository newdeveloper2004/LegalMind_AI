"""Topic check for a built index: run the two sample cases (the ones in sample_ruling_*.pdf)
and print the top-5 precedents, so you can see at a glance whether they are on topic.

    python scripts/check_topics.py                       # uses JUDGESIM_INDEX_DIR (default artifacts/index)
    python scripts/check_topics.py --index artifacts/index --json topic_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judge_sim.config import settings  # noqa: E402
from judge_sim.retrieval.hybrid import HybridIndex  # noqa: E402

CASES = [
    {"name": "Contract: unpaid construction materials", "legal_area": "Contract Law", "jurisdiction": "Punjab",
     "expect": ["contract", "price", "goods", "supply", "payment", "recovery", "sale"],
     "facts": "The plaintiff entered into a supply agreement with the defendant for the supply of construction "
              "materials. The defendant received the materials worth PKR 2,500,000 but failed to make payment "
              "despite multiple written demands. The plaintiff seeks recovery of the amount with markup and costs."},
    {"name": "Employment: dismissal without show cause", "legal_area": "Employment Law", "jurisdiction": "Federal",
     "expect": ["dismiss", "show cause", "inquiry", "reinstat", "service", "employee", "back benefits"],
     "facts": "The employee was dismissed from service without a show cause notice or inquiry after 12 years of "
              "service. He seeks reinstatement with back benefits."},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=settings.index_dir)
    ap.add_argument("--json")
    a = ap.parse_args()
    meta = json.loads((Path(a.index) / "index_meta.json").read_text())
    print(f"index: {a.index}  embedder={meta['embedder']}  chunks={meta['n_chunks']}")
    idx = HybridIndex.load(a.index)
    out = []
    for case in CASES:
        hits = idx.search(case["facts"], top_k=5, jurisdiction=case["jurisdiction"], legal_area=case["legal_area"])
        print(f"\n== {case['name']}")
        rows = []
        for i, h in enumerate(hits, 1):
            text = h.best_chunk.text.lower()
            on_topic = any(k in text for k in case["expect"])
            rows.append({"rank": i, "case_name": h.judgment.case_name, "court": h.judgment.court.value,
                         "year": h.judgment.year, "citation": h.judgment.citation, "score": round(h.score, 3),
                         "keyword_match": on_topic, "excerpt": h.best_chunk.text[:300]})
            flag = "on-topic" if on_topic else "CHECK"
            print(f"{i}. [{flag}] {h.judgment.case_name or '(no name)'} | {h.judgment.court.value} {h.judgment.year} "
                  f"| {h.judgment.citation} | score {h.score:.2f}")
            print(f"     {h.best_chunk.text[:220].strip()}...")
        print(f"   keyword-matched: {sum(r['keyword_match'] for r in rows)}/5")
        out.append({"case": case["name"], "results": rows})
    if a.json:
        Path(a.json).write_text(json.dumps({"embedder": meta["embedder"], "cases": out}, indent=2))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
