"""Check the rebuilt JudgeSim dataset against literal archive text and frozen split locks."""
from collections import Counter
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from rebuild_structured_dataset import CORPUS, DEFAULT, HEADER, NUMBER, SPLIT, normalized
from score import read_rows


def verify(out):
    manifest = json.loads((out / "manifest.json").read_bytes())
    def digest(path):
        with path.open("rb") as data:
            return sha256(data.read()).hexdigest()
    assert digest(CORPUS) == manifest["corpus_sha256"]
    for name, expected in manifest["sha256"].items():
        assert digest(out / name) == expected, name
    for name, expected in manifest["held_out_sha256"].items():
        assert digest(SPLIT / name) == expected, name

    def entries(path):
        rows = read_rows(path)
        index = {r["judgment_id"]: r for r in rows}
        assert len(rows) == len(index), path
        return index

    records = entries(out / "case_records.jsonl")
    training_ids = entries(SPLIT / "train_meta.jsonl").keys()
    validation_ids = entries(SPLIT / "val_meta.jsonl").keys()
    test_ids = entries(SPLIT / "test_meta.jsonl").keys()
    assert len(training_ids) == 2901 and len(validation_ids) == 273 and len(test_ids) == 284
    assert records.keys() <= training_ids and not records.keys() & (validation_ids | test_ids)
    with gzip.open(CORPUS, "rt", encoding="utf8") as data:
        docs = {r["judgment_id"]: r["full_text"] for line in data if (r := json.loads(line))["judgment_id"] in records}
    assert docs.keys() == records.keys()
    for jid, row in records.items():
        assert row["split"] == "train"
        source = docs[jid]
        assert sha256(source.encode()).hexdigest() == row["source_sha256"], jid
        start, end = row["order_offsets"]
        assert source[start:end] == row["court_order"], jid
        slices = row["facts_excerpt_offsets"]
        assert all(0 <= a < b < start for a, b in slices), jid
        assert all(a[1] <= b[0] for a, b in zip(slices, slices[1:])), jid
        assert "\n".join(source[a:b] for a, b in slices) == row["facts"], jid
        for section in row["law_evidence"]:
            assert section["evidence"] in source, (jid, section["id"])

    audit = Counter(training_ids=len(training_ids), validation_ids=len(validation_ids), test_ids=len(test_ids))
    for name in ("simulation", "order_extraction"):
        indexed = list(entries(out / f"{name}_meta.jsonl").values())
        dataset = read_rows(out / f"{name}_train.jsonl")
        for meta, row in zip(indexed, dataset, strict=True):
            jid = meta["judgment_id"]
            record = records[jid]
            assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"], jid
            assert meta["split"] == "train" and meta["source_sha256"] == record["source_sha256"]
            output = json.loads(row["messages"][-1]["content"])
            user = row["messages"][1]["content"]
            order = record["court_order"]
            facts = record["facts"]
            if name == "order_extraction":
                assert user == "OPERATIVE ORDER:\n" + order
                assert output == record["order_target"]
                annotations = output["formal_orders"] + output["operative_actions"]
                for item in annotations:
                    assert item["quote"] in order
                    for key in ("scope", "recipient", "deadline"):
                        if key in item:
                            assert item[key] in item["quote"]
                    if item.get("scope_evidence"):
                        assert item["scope_evidence"] in order
                    audit["literal_operative_annotations"] += 1
                continue
            assert user.split(HEADER)[0] == "CASE FACTS AND PROCEDURAL HISTORY:\n" + facts
            assert order not in user
            assert all(record["law_evidence"][n - 1]["status"] == "court_text_support" for n in output["applicable_law"])
            for decision in output["dispositions"]:
                for field in ("scope", "remedy", "remand_to", "deadline"):
                    assert all(number in facts and number in docs[jid] for number in NUMBER.findall(decision[field])), (
                        jid, field, decision[field])
                assert not decision["remand_to"] or normalized(decision["remand_to"]) in normalized(facts)
                assert not decision["deadline"] or decision["deadline"] in facts
                for clause in decision["order_changes"]:
                    assert all(number in facts and number in order for part in clause.values()
                               for number in NUMBER.findall(part))
                audit["simulation_dispositions"] += 1
        audit[f"{name}_examples_verified"] = len(dataset)
    assert sum(1 for record in records.values() if record["facts"]) == len(
        [r for r in records.values() if r["facts_excerpt_offsets"]])
    catalog_file = out / "training_catalog.jsonl"
    if catalog_file.exists():
        catalog = entries(catalog_file)
        assert catalog.keys() == training_ids
        assert not catalog.keys() & (validation_ids | test_ids)
        assert {jid for jid, row in catalog.items() if row["simulation"]} == entries(out / "simulation_meta.jsonl").keys()
        assert {jid for jid, row in catalog.items() if row["order_extraction"]} == entries(out / "order_extraction_meta.jsonl").keys()
        audit["training_catalog_records_verified"] = len(catalog)
    audit["source_order_records_verified"] = len(records)
    audit["predecision_fact_records_verified"] = sum(bool(r["facts"]) for r in records.values())
    audit["held_out_examples_exported"] = 0
    audit_path = out / "verification.json"
    audit_path.write_text(json.dumps(dict(audit), indent=2) + "\n", encoding="utf8")
    print(audit_path)
    print(json.dumps(dict(audit), indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=DEFAULT)
    verify(args.parse_args().out)
