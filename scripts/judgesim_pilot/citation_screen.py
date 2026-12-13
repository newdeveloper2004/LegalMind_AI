"""Measure explicit court-text corroboration of citations on locked validation prompts."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path

import freeze
from source_grounded import CORPUS, HEADER, END, load_builder
from score import read_rows


def prepare(out):
    folder = freeze.ARCHIVE / "step957-pilot-evaluation"
    lock = json.loads((folder / "evaluation-lock.json").read_text(encoding="utf-8"))
    prompts = folder / "validation-inputs.jsonl"
    assert sha256(prompts.read_bytes()).hexdigest() == lock["sha256"][prompts.name]
    packets = {row["judgment_id"]: row["excerpts"] for row in read_rows(freeze.VALIDATION_RETRIEVAL)}
    inputs = {row["judgment_id"]: row for row in read_rows(prompts)}
    assert len(inputs) == 273 and inputs.keys() == packets.keys()
    labels = freeze.load_labels()
    builder = load_builder()
    lookup, _ = builder.provisions()
    references = {}
    with gzip.open(CORPUS, "rt", encoding="utf-8") as stream:
        for line in stream:
            doc = json.loads(line)
            jid = doc["judgment_id"]
            if jid not in inputs:
                continue
            excerpts = packets[jid]
            prompt = inputs[jid]["messages"][1]["content"]
            rendered = "\n\n".join(f"[{i}] {labels[item['id']]}\n{item['excerpt']}"
                                    for i, item in enumerate(excerpts, 1))
            assert prompt.partition(HEADER)[2] == rendered + END, jid
            cited = {
                match.section.section_id
                for match in lookup.find(builder.law_aliases(doc["full_text"]), doc["legal_area"])
            }
            references[jid] = {
                "provided_count": len(excerpts),
                "corroborated_indices": [i for i, item in enumerate(excerpts, 1) if item["id"] in cited],
            }
    assert references.keys() == inputs.keys()
    out.write_text(json.dumps(references, indent=2) + "\n", encoding="utf-8")
    print(f"Built screens for {len(references)} cases")


def assess(references, predictions):
    rows = {row["judgment_id"]: row for row in read_rows(predictions)}
    assert rows.keys() == references.keys()
    totals = Counter()
    for jid, ref in references.items():
        ruling = rows[jid].get("ruling")
        if ruling is None:
            continue
        selected = ruling["applicable_law"]
        maximum = ref["provided_count"]
        in_range = {i for i in selected if 1 <= i <= maximum}
        saved = set(ref["corroborated_indices"])
        totals["valid_response"] += 1
        totals["first_index_selected"] += 1 in in_range
        totals["cases_selected_every_excerpt"] += maximum > 0 and len(in_range) == maximum
        totals["cases_with_out_of_range_indices"] += any(i not in in_range for i in selected)
        if saved:
            totals["covered_valid_cases"] += 1
            totals["selected_corroborated_indices"] += len(saved & in_range)
            totals["selected_in_range_indices_on_covered_cases"] += len(in_range)
            totals["offered_corroborated_indices"] += len(saved)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.predictions:
        prepare(args.reference)
        return
    references = json.loads(args.reference.read_text(encoding="utf-8"))
    results = {
        "validation_cases": len(references),
        "cases_with_corroborated_excerpt": sum(bool(ref["corroborated_indices"])
                                              for ref in references.values()),
        "models": {str(path): assess(references, path) for path in args.predictions},
        "method": "Counts exact statute identifiers mentioned in the court text. Mention does not establish applicability.",
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
