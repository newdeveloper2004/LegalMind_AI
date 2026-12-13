"""Compare actual paired generations against the same 234 remedy targets."""
import json
from hashlib import sha256
from zipfile import ZipFile

from score_request_first import DATA, DEST, FILE, OUT, WEB, index, score_model


def main():
    refs = index(OUT / "validation/references.jsonl")
    cases = index(WEB / "website-cases.jsonl")
    aliases = json.loads(FILE.read_bytes())
    test_ids = index(DATA / "test_meta.jsonl").keys()
    assert len(refs) == 273 and refs.keys() == cases.keys() == index(DATA / "val_meta.jsonl").keys()
    assert len(test_ids) == 284 and not test_ids & refs.keys()
    plans = json.loads((DEST / "reviewed-plans.json").read_bytes())
    summary = {}
    previous = {}
    protocols = [
        ("baseline", "scope-v1", "inference"),
        ("role-checked", "scope-role-v3", "inference"),
        ("reviewed", "reviewed-plan-v1", "reviewed"),
    ]
    with ZipFile(DEST / "inference.zip") as source:
        original = list(map(json.loads, source.read("v3-validation-requests.jsonl").splitlines()))
    for protocol, prefix, bundle in protocols:
        with ZipFile(DEST / f"{bundle}.zip") as inputs:
            raw = inputs.read("v3-validation-requests.jsonl")
            digest = sha256(raw).hexdigest()
            assert digest == json.loads(inputs.read("inference-lock.json"))["requests_sha256"]
            if protocol == "reviewed":
                for row, base in zip(map(json.loads, raw.splitlines()), original, strict=True):
                    assert row.pop("reviewed_plan") == plans[row["judgment_id"]]["plan"]
                    assert row == base
        with ZipFile(DEST / f"{prefix}-paired-predictions.zip") as archive:
            for model in ("balanced", "structured-v3"):
                rows = list(map(json.loads, archive.open(model + ".jsonl")))
                assert len(rows) == 273 and {r["judgment_id"] for r in rows} == refs.keys()
                for row in rows:
                    assert row["requests_sha256"] == digest and row["task"] == "scope_simulation"
                    assert row["finish_reason"] == "stop", (model, row["judgment_id"], row["finish_reason"])
                    if protocol == "reviewed":
                        decisions = json.loads(row["raw"])["dispositions"]
                        assigned = plans[row["judgment_id"]]["plan"]
                        assert [{k: d[k] for k in ("scope", "current_request")} for d in decisions] == assigned
                counts, detail = score_model(rows, refs, cases, aliases)
                assert counts["remedy_targets"] == 234
                hits = {(r["judgment_id"], i): t["linked_remedy"]
                        for r in detail for i, t in enumerate(r["targets"]) if t["linked_remedy"] is not None}
                if protocol == "reviewed":
                    for prior in ("baseline", "role-checked"):
                        old = previous[prior, model]
                        assert old.keys() == hits.keys()
                        counts["gains_vs_" + prior] = sum(hits[k] and not old[k] for k in hits)
                        counts["losses_vs_" + prior] = sum(old[k] and not hits[k] for k in hits)
                    (DEST / f"reviewed-{model}-scores.jsonl").write_text(
                        "".join(json.dumps(r) + chr(10) for r in detail), encoding="utf8")
                previous[protocol, model] = hits
                summary[protocol + "/" + model] = counts
                print(protocol, model, counts["linked_remedies"], counts["remedy_action_any_scope"],
                      counts["linked_scoped_remedies"], counts["decisions"], flush=True)
    (DEST / "reviewed-comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
