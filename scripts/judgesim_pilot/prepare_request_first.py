"""Package only the fixed validation inputs for the request-first comparison."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from proceedings_rescore import ART, DATA, RUN, WEB, index

DEST = ART / "step957-scope-run"

def main():
    cases = index(WEB / "website-cases.jsonl")
    split_lock = json.loads((RUN / "v3-evaluation-lock.json").read_bytes())
    for name, expected in split_lock["held_out_sha256"].items():
        assert sha256((DATA / name).read_bytes()).hexdigest() == expected
    test_ids = index(DATA / "test_meta.jsonl").keys()
    assert len(test_ids) == 284 and not cases.keys() & test_ids
    assert len(cases) == 273 and cases.keys() == index(DATA / "val_meta.jsonl").keys()
    DEST.mkdir(exist_ok=True)
    with ZipFile(RUN / "v3-inference.zip") as prior:
        lock = json.loads(prior.read("inference-lock.json"))
        old = prior.read("v3-validation-requests.jsonl")
        assert sha256(old).hexdigest() == lock["requests_sha256"] == split_lock["requests_sha256"]
        rows = [r for r in map(json.loads, old.splitlines()) if r["task"] == "simulation"]
        assert len(rows) == 273 and {r["judgment_id"] for r in rows} == cases.keys()
        for row in rows:
            row.update(task="scope_simulation", facts=cases[row["judgment_id"]]["case"]["facts"])
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        lock.update(requests_sha256=sha256(raw).hexdigest(), task_counts={"scope_simulation":273})
        with ZipFile(DEST / "inference.zip", "w", ZIP_DEFLATED) as out:
            out.writestr("v3-validation-requests.jsonl", raw)
            out.writestr("chat_template.jinja", prior.read("chat_template.jinja"))
            out.writestr("inference-lock.json", json.dumps(lock))
    (DEST / "input-lock.json").write_text(json.dumps(lock, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
