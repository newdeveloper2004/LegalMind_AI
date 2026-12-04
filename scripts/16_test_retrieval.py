"""Quick check of the LegalMind hybrid retriever on sample questions (prints the top hits per question).

    python scripts/16_test_retrieval.py                 # built-in sample questions
    python scripts/16_test_retrieval.py "your question"
"""

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "application"))
from legalmind_rag.retriever import Retriever  # noqa: E402

SAMPLES = [
    ("What is the punishment for qatl-i-amd?", None),
    ("What does the Constitution say about the right to a fair trial?", {"constitution"}),
    ("Can bail be granted in a non-bailable offence?", None),
    ("My landlord wants to evict me because I paid the rent late. Can he?", None),
    ("Is an agreement without consideration void?", {"statute"}),
    ("What is the minimum wage an employer must pay a worker?", None),
    ("Can a wife get khula if the husband refuses divorce?", None),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    r = Retriever()
    qs = [(q, None) for q in sys.argv[1:]] or SAMPLES
    for q, types in qs:
        t0 = time.time()
        hits = r.search(q, k=5, doc_types=types)
        print(f"\nQ: {q}" + (f"   [only {', '.join(sorted(types))}]" if types else "") + f"   ({time.time() - t0:.2f} s)")
        for i, h in enumerate(hits, 1):
            title = f" — {h['title'][:60]}" if h.get("title") else ""
            print(f"  {i}. {h['header']}{title}")
            print(f"     {h['text'][:160]}...")


if __name__ == "__main__":
    main()
