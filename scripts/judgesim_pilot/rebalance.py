"""Repackage the locked pilot with capped, reproducible verdict resampling."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "judge-simulation/artifacts"
SPLITS = ROOT / "output/finetune/judgesim"
BASE = ARTIFACTS / "JudgeSim-Step957-Resumable-Train-Bundle.zip"
BUNDLE = ARTIFACTS / "JudgeSim-Step957-Balanced-Train-Bundle.zip"
QUOTAS = {
    "Dismissed": 190, "Allowed": 180, "Acquitted": 155, "Remanded": 180,
    "Bail granted": 122, "Bail refused": 57, "Partly allowed": 42,
    "Mixed outcomes": 39, "Bail cancelled": 4, "Disposed with directions": 1,
}
MAX_COPIES = 3
DISMISSAL_TEMPLATE = "Dismiss the request."


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def select_dismissals(rows, case_types, count, rng):
    specific = [m for m in rows if m["remedy"] != DISMISSAL_TEMPLATE]
    assert len(specific) <= count <= len(rows)
    groups = defaultdict(list)
    for meta in rows:
        if meta["remedy"] == DISMISSAL_TEMPLATE:
            groups[(meta["court"], str(case_types[meta["judgment_id"]]))].append(meta)
    for group in groups.values():
        rng.shuffle(group)
    # Cycle across court and case type to retain examples of infrequent procedures.
    keys = sorted(groups)
    rng.shuffle(keys)
    picked = specific.copy()
    while len(picked) < count:
        for key in keys:
            if groups[key] and len(picked) < count:
                picked.append(groups[key].pop())
    return picked


def build():
    rng = random.Random(957)
    with ZipFile(BASE) as source:
        lock = json.loads(source.read("lock.json"))
        original = source.read("train.jsonl")
        assert sha256(original).hexdigest() == lock["training_files"]["train.jsonl"]
        assert original == (SPLITS / "facts_statutes/train.jsonl").read_bytes()
        for name, expected in lock["held_out_sha256"].items():
            assert sha256((SPLITS / name).read_bytes()).hexdigest() == expected
        excluded = {
            row["judgment_id"]
            for name in ("val_meta.jsonl", "test_meta.jsonl")
            for row in read_rows(SPLITS / name)
        }
        case_types = {r["judgment_id"]: r["case_type"] for r in read_rows(SPLITS / "train_meta.jsonl")}
        source_by_id = {}
        groups = defaultdict(list)
        for line, meta in zip(original.splitlines(keepends=True),
                              read_rows(SPLITS / "facts_statutes/train_meta.jsonl"), strict=True):
            jid = meta["judgment_id"]
            row = json.loads(line)
            target = json.loads(row["messages"][-1]["content"])
            assert jid not in source_by_id and jid in case_types and jid not in excluded
            assert target["verdict"] == meta["verdict"] and target["remedy"] == meta["remedy"]
            source_by_id[jid] = line
            groups[meta["verdict"]].append(meta)
        assert set(groups) == set(QUOTAS)
        assert len(source_by_id) == sum(QUOTAS.values()) == lock["training"]["training_examples"]

        selected = []
        for label, count in QUOTAS.items():
            rows = groups[label]
            if label == "Dismissed":
                selected.extend(select_dismissals(rows, case_types, count, rng))
                continue
            assert len(rows) <= count <= MAX_COPIES * len(rows)
            complete, remainder = divmod(count, len(rows))
            # Give case-specific targets priority when only part of a cycle is repeated.
            frequency = Counter(row["remedy"] for row in rows)
            remainder_rows = rows.copy()
            rng.shuffle(remainder_rows)
            remainder_rows.sort(key=lambda row: frequency[row["remedy"]])
            selected.extend(rows * complete + remainder_rows[:remainder])
        rng.shuffle(selected)
        copies = Counter(row["judgment_id"] for row in selected)
        assert max(copies.values()) <= MAX_COPIES and excluded.isdisjoint(copies)
        assert Counter(row["verdict"] for row in selected) == QUOTAS
        data = b"".join(source_by_id[row["judgment_id"]] for row in selected)
        lock["training_files"]["train.jsonl"] = sha256(data).hexdigest()
        temporary = BUNDLE.with_suffix(".zip.part")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as target:
            for name in source.namelist():
                if name not in {"train.jsonl", "lock.json"}:
                    target.writestr(source.getinfo(name), source.read(name))
            target.writestr(ZipInfo("train.jsonl"), data, compress_type=ZIP_DEFLATED)
            target.writestr(ZipInfo("lock.json"), json.dumps(lock, indent=2) + "\n",
                            compress_type=ZIP_DEFLATED)
        with ZipFile(temporary) as target:
            assert target.testzip() is None and target.read("train.jsonl") == data
        temporary.replace(BUNDLE)
    report = {
        "original_counts": {label: len(rows) for label, rows in sorted(groups.items())},
        "balanced_counts": QUOTAS,
        "unique_examples": len(copies),
        "total_examples": len(selected),
        "max_copies_per_case": max(copies.values()),
        "generic_dismissals_before": sum(r["remedy"] == DISMISSAL_TEMPLATE for r in groups["Dismissed"]),
        "generic_dismissals_after": sum(r["remedy"] == DISMISSAL_TEMPLATE for r in selected),
        "held_out_overlap": 0,
        "training_sha256": sha256(data).hexdigest(),
        "bundle_sha256": sha256(BUNDLE.read_bytes()).hexdigest(),
        "case_ids_in_training_order": [row["judgment_id"] for row in selected],
    }
    BUNDLE.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "case_ids_in_training_order"}))


if __name__ == "__main__":
    build()
