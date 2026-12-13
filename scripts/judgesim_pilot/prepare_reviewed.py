"""Build validation-only requests with source-reviewed plans, excluding scoring fields."""
import json
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_request_first import DATA, DEST, index


def main():
    plans = json.loads((DEST / "reviewed-plans.json").read_bytes())
    validation = index(DATA / "val_meta.jsonl")
    test_ids = index(DATA / "test_meta.jsonl").keys()
    assert plans.keys() == validation.keys() and len(validation) == 273
    assert len(test_ids) == 284 and not test_ids & plans.keys()
    with ZipFile(DEST / "inference.zip") as old:
        template = old.read("chat_template.jinja")
        raw = old.read("v3-validation-requests.jsonl")
        lock = json.loads(old.read("inference-lock.json"))
    assert sha256(raw).hexdigest() == lock["requests_sha256"]
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == 273 and {r["judgment_id"] for r in rows} == plans.keys()
    for row in rows:
        record = plans[row["judgment_id"]]
        assert record["source_url"] and record["plan"]
        for entry in record["plan"]:
            assert set(entry) == {"scope", "current_request"}
            assert 0 < len(entry["scope"]) <= 160 and 0 < len(entry["current_request"]) <= 240
        row["reviewed_plan"] = record["plan"]
    payload = b"".join(json.dumps(row, ensure_ascii=False).encode() + bytes([10]) for row in rows)
    lock["requests_sha256"] = sha256(payload).hexdigest()
    with ZipFile(DEST / "reviewed.zip", "w", ZIP_DEFLATED) as out:
        out.writestr("v3-validation-requests.jsonl", payload)
        out.writestr("inference-lock.json", json.dumps(lock))
        out.writestr("chat_template.jinja", template)
    print(lock["requests_sha256"])


if __name__ == "__main__":
    main()
