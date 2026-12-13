"""Package the verified train-only data and original step-957 adapter for one v3 epoch."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from freeze import ARCHIVE, SPLIT, hash_file
from score import read_rows

HERE = Path(__file__).resolve().parent
ART = ARCHIVE / "step957-v3-run"
V3 = SPLIT / "structured_v3"
BUNDLE = ART / "JudgeSim-Step957-V3-Train-Bundle.zip"
BASE = ARCHIVE / "JudgeSim-Step957-Balanced-Train-Bundle.zip"


def main():
    lock = json.loads((V3 / "manifest.json").read_bytes())
    proof = json.loads((V3 / "verification.json").read_bytes())
    for name, expected in lock["held_out_sha256"].items():
        assert hash_file(SPLIT / name) == expected
    ids = {part: {row["judgment_id"] for row in read_rows(SPLIT / f"{part}_meta.jsonl")}
           for part in ("train", "val", "test")}
    assert [len(ids[part]) for part in ids] == [2901, 273, 284]
    assert ids["train"].isdisjoint(ids["val"] | ids["test"])
    tasks = {}
    for task in ("simulation", "order_extraction"):
        source = V3 / f"{task}_train.jsonl"
        metadata = V3 / f"{task}_meta.jsonl"
        assert hash_file(source) == lock["sha256"][source.name]
        assert hash_file(metadata) == lock["sha256"][metadata.name]
        meta = read_rows(metadata)
        examples = read_rows(source)
        assert len(meta) == len(examples) == proof[f"{task}_examples_verified"]
        assert len({r["judgment_id"] for r in meta}) == len(examples)
        assert all(row["split"] == "train" and row["judgment_id"] in ids["train"] for row in meta)
        tasks[task] = [{"task": task, "messages": row["messages"]} for row in examples]
    count = sum(map(len, tasks.values()))
    data = "".join(json.dumps(item, ensure_ascii=False) + "\n" for rows in tasks.values()
                   for item in rows).encode()
    ART.mkdir(parents=True, exist_ok=True)
    with ZipFile(BASE) as original:
        original_lock = json.loads(original.read("lock.json"))
        assert original_lock["held_out_sha256"] == lock["held_out_sha256"]
        config = dict(original_lock["training"])
        config.update(training_examples=count, task_counts={name: len(rows) for name, rows in tasks.items()},
                      task_weights={name: count / (2 * len(rows)) for name, rows in tasks.items()})
        payload = {name: original.read(name) for name in original.namelist() if name.startswith("checkpoint-957/")}
        assert "checkpoint-957/adapter_model.safetensors" in payload
        for name, digest in config["checkpoint_sha256"].items():
            assert sha256(payload[f"checkpoint-957/{name}"]).hexdigest() == digest
    payload.update({"train.jsonl": data, **{name: (HERE / name).read_bytes() for name in ("train.py", "resume.py")}})
    record = {
        "training": config, "held_out_sha256": lock["held_out_sha256"],
        "dataset_manifest_sha256": hash_file(V3 / "manifest.json"),
        "training_files": {name: sha256(content).hexdigest() for name, content in payload.items()
                           if not name.startswith("checkpoint-957/")},
    }
    payload["lock.json"] = (json.dumps(record, indent=2) + "\n").encode()
    unchanged = False
    if BUNDLE.is_file():
        with ZipFile(BUNDLE) as package:
            unchanged = set(package.namelist()) == payload.keys() and all(
                sha256(package.read(name)).digest() == sha256(content).digest()
                for name, content in payload.items()
            )
    if not unchanged:
        with tempfile.NamedTemporaryFile(dir=ART, delete=False) as handle:
            partial = Path(handle.name)
        with ZipFile(partial, "w", compression=ZIP_DEFLATED) as package:
            for name, value in payload.items():
                package.writestr(name, value)
        with ZipFile(partial) as package:
            assert package.testzip() is None
        partial.replace(BUNDLE)
    report = {"bundle_sha256": hash_file(BUNDLE), "training": config,
              "validation_exported": 0, "test_exported": 0}
    (ART / "training-bundle-lock.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
