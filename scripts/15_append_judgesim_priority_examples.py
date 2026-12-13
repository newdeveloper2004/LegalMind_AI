"""Append independently source-checked priority cases to the JudgeSim training split."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("judgesim_builder", HERE / "14_build_judgesim_facts_statutes.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def ordered_excerpt(excerpt, source):
    """Check each retained line against the source in source order."""
    text = builder.normalized(source)
    offset = 0
    for line in excerpt.splitlines():
        clause = builder.normalized(line)
        if clause:
            match = text.find(clause, offset)
            if match < 0:
                return False
            offset = match + len(clause)
    return offset > 0


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_reviewed(base, output):
    reviews = read_json(HERE / "judgesim_priority_review.json")
    manifest = read_json(base / "manifest.json")
    examples = list(builder.lines(base / "train.jsonl"))
    metadata = list(builder.lines(base / "train_meta.jsonl"))
    remaining = {r["judgment_id"]: r for r in builder.lines(base / "withheld.jsonl")}
    assert 80 <= len(reviews) <= 120
    assert len(examples) == len(metadata) == manifest["emitted_training_cases"]

    train = builder.split("train",2901)
    val = builder.split("val",273)
    test = builder.split("test",284)
    blocked = val.keys() | test.keys()
    assert not reviews.keys() & blocked
    assert set(reviews) <= train.keys()
    assert val.keys().isdisjoint(test.keys())
    checked_files = {name: builder.file_hash(builder.DATA / name) for name in manifest["held_out_sha256"]}
    assert checked_files == manifest["held_out_sha256"]

    old = {m["judgment_id"]: (e,m) for e,m in zip(examples,metadata,strict=True)}
    assert len(old) == len(metadata) and old.keys().isdisjoint(blocked | remaining.keys())
    assert old.keys() | remaining.keys() == train.keys()
    assert all(jid in remaining or old[jid][1]["verification"] == "priority_source_checked" for jid in reviews)

    relevant = blocked | reviews.keys()
    corpus = builder.ROOT / "output/court_judgments/cleaned_judgments.jsonl.gz"
    with gzip.open(corpus,"rt",encoding="utf-8") as handle:
        docs = {r["judgment_id"]:r for line in handle if (r:=json.loads(line))["judgment_id"] in relevant}
    assert reviews.keys() <= docs.keys()
    held_sources = {key for jid in blocked if jid in docs and (key:=builder.document_key(docs[jid]))[0]}
    held_text = {builder.normalized(docs[jid]["full_text"]) for jid in blocked if jid in docs}
    held_facts = {builder.normalized(facts) for _,facts in [*val.values(),*test.values()]}
    _, sections = builder.provisions()
    additions = Counter()

    for jid, review in reviews.items():
        if jid in old:
            existing = old[jid][1]
            assert existing["verdict"] == review["verdict"] and existing["remedy"] == review["remedy"]
            continue
        if remaining[jid]["reason"].startswith("duplicates_"):
            raise ValueError(f"{jid} was withheld as a duplicate")
        legacy, facts = train[jid]
        doc = docs[jid]
        raw = doc["full_text"]
        key = builder.document_key(doc)
        assert (not key[0] or key not in held_sources) and builder.normalized(raw) not in held_text, jid
        assert builder.normalized(facts) not in held_facts, jid

        order = review["operative_passage"]
        assert sha256(raw.encode("utf-8")).hexdigest() == review["source_sha256"], jid
        assert order in raw and review["order_anchor"] in order, jid
        for fact in review.get("procedural_facts",[]):
            assert fact in raw[:raw.rfind(order)] and fact not in order, jid
            facts += "\n" + fact
        assert order not in facts and builder.normalized(facts) not in held_facts, jid
        refs = review["statutes"]
        assert refs and len({r["id"] for r in refs}) == len(refs), jid
        for statute in refs:
            source = raw if statute.get("provenance") == "statute_quoted_in_judgment" else sections[statute["id"]].text
            assert ordered_excerpt(statute["excerpt"],source), (jid,statute["id"])
            if reference := statute.get("judgment_reference"):
                assert reference.casefold() in raw.casefold(), (jid,statute["id"])

        law = "\n\n".join(f"[{i}] {r['label']}\n{r['excerpt']}" for i,r in enumerate(refs,1))
        answer = {
            "applicable_law":list(range(1,len(refs)+1)),
            "verdict":review["verdict"],
            "remedy":review["remedy"],
        }
        assert answer["verdict"] in builder.KEYS and answer["remedy"].strip(), jid
        prompt=f"CASE FACTS:\n{facts}\n\nSTATUTE EXCERPTS:\n{law}\n\nDecide the case."
        assert order not in prompt, jid
        examples.append({"messages":[
            {"role":"system","content":builder.SYSTEM},
            {"role":"user","content":prompt},
            {"role":"assistant","content":json.dumps(answer,ensure_ascii=False)},
        ]})
        metadata.append({
            "judgment_id":jid, "court":doc["court"], "source_url":doc["source_url"],
            "legacy_verdict":legacy["verdict"], "verdict":answer["verdict"], "remedy":answer["remedy"],
            "verification":"priority_source_checked", "operative_passage":order,
            "order_anchor":review["order_anchor"], "source_sha256":review["source_sha256"],
            "statutes":[{k:v for k,v in r.items() if k!="excerpt"} for r in refs],
        })
        del remaining[jid]
        additions[answer["verdict"]]+=1

    assert not remaining.keys() & reviews.keys()
    assert len(metadata) == len(examples) and len(metadata)+len(remaining)==len(train)
    assert checked_files == {name:builder.file_hash(builder.DATA/name) for name in checked_files}
    result = {
        **manifest, "emitted_training_cases":len(metadata), "withheld_cases":len(remaining),
        "by_verification":dict(Counter(r["verification"] for r in metadata)),
        "verdicts":dict(Counter(r["verdict"] for r in metadata)),
        "withheld_reasons":dict(Counter(r["reason"] for r in remaining.values())),
        "priority_review_cases":len(reviews),
        "priority_review_verdicts":dict(Counter(r["verdict"] for r in reviews.values())),
    }
    output.mkdir(parents=True,exist_ok=True)
    for filename,rows in (("train.jsonl",examples),("train_meta.jsonl",metadata),("withheld.jsonl",remaining.values())):
        tmp=output/(filename+".tmp")
        with tmp.open("w",encoding="utf-8",newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row,ensure_ascii=False)+"\n")
        tmp.replace(output/filename)
    temp=output/"manifest.json.tmp"
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    temp.replace(output/"manifest.json")
    print(json.dumps({"added":sum(additions.values()),"additions_by_verdict":dict(additions),
                      "total":len(metadata),"withheld":len(remaining)},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=builder.DEST)
    parser.add_argument("--out-dir", type=Path, default=builder.DEST)
    args=parser.parse_args()
    if args.out_dir.resolve()==builder.DATA:
        parser.error("write only to the facts-and-statutes directory or a separate staging directory")
    append_reviewed(args.base_dir,args.out_dir)
