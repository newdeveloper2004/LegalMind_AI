"""Read-only audit of the locked Structured V3 simulation and extraction inputs."""
import csv
import json
import re
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path("output/finetune/judgesim/structured_v3")
RUN = Path("judge-simulation/artifacts/step957-v3-run")
EVAL = RUN.parent / "step957-scope-run"
PHRASE = "Dismiss the current request."


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def save_csv(name, rows):
    with (RUN/name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify():
    bundle = RUN/"JudgeSim-Step957-V3-Train-Bundle.zip"
    expected = json.loads((RUN/"training-bundle-lock.json").read_bytes())
    assert digest(bundle) == expected["bundle_sha256"]
    with ZipFile(bundle) as archive:
        lock = json.loads(archive.read("lock.json"))
        raw = archive.read("train.jsonl")
        assert sha256(raw).hexdigest() == lock["training_files"]["train.jsonl"]
    assert digest(DATA/"manifest.json") == lock["dataset_manifest_sha256"]
    manifest = json.loads((DATA/"manifest.json").read_bytes())
    for name, hash_value in manifest["sha256"].items():
        assert digest(DATA/name) == hash_value
    with ZipFile(RUN/"JudgeSim-Step957-Structured-V3-Final.zip") as final:
        log = json.loads(final.read("pilot_run.json"))
    counts = Counter()
    for step in log["steps"]:
        counts.update(step["task_examples"])
    assert counts == lock["training"]["task_counts"] == log["config"]["task_counts"]
    tokens = list(map(json.loads,raw.splitlines()))
    train = {m["judgment_id"] for m in read(DATA.parent/"train_meta.jsonl")}
    validation = {m["judgment_id"] for m in read(DATA.parent/"val_meta.jsonl")}
    assert len(validation)==273 and not train & validation
    # Only the frozen test metadata checksum is needed. Do not load test examples.
    assert digest(DATA.parent/"test_meta.jsonl")==lock["held_out_sha256"]["test_meta.jsonl"]
    assert manifest["test_size"]==284 and manifest["held_out_examples_exported"]==0
    for task in counts:
        meta = read(DATA/f"{task}_meta.jsonl")
        rows = read(DATA/f"{task}_train.jsonl")
        assert len(meta)==len(rows)==counts[task]
        assert all(m["split"]=="train" and m["judgment_id"] in train for m in meta)
        assert [r["messages"] for r in tokens if r["task"]==task]==[r["messages"] for r in rows]
    return manifest, tokens, validation


def characterize(meta, messages, record):
    facts, law = messages[1]["content"].split("\n\nSTATUTE EXCERPTS:")
    facts = facts.split(":\n",1)[1]
    assert facts == record["facts"]
    target = json.loads(messages[2]["content"])
    decisions = target["dispositions"]
    first = decisions[0]
    return dict(judgment_id=meta["judgment_id"], verdict=meta["verdict"], area=record["legal_area"],
                words=len(facts.split()), prior_dismissal=bool(re.search(r"\bdismiss\w*",facts,re.I)),
                prior_allowance=bool(re.search(r"\ballow\w*",facts,re.I)),
                cited=len(target["applicable_law"]), offered=len(re.findall(r"(?m)^\[\d+\]",law)),
                dispositions=len(decisions), scope=first["scope"], remedy=first["remedy"],
                remand_to=first["remand_to"], deadline=first["deadline"],
                facts=facts, full_target=messages[2]["content"], order=record["court_order"],
                source=record["source_url"])


def compare(rows):
    comparison = {}
    for label in ("Allowed","Dismissed"):
        group = [r for r in rows if r["verdict"]==label]
        comparison[label] = dict(n=len(group),median_words=median(r["words"] for r in group),
            under_100=sum(r["words"]<100 for r in group),
            mentions_dismiss=sum(r["prior_dismissal"] for r in group),
            mentions_allow=sum(r["prior_allowance"] for r in group),
            areas=Counter(r["area"] for r in group), remedies=Counter(r["remedy"] for r in group),
            generic_scope=sum(r["scope"]=="Current request" for r in group),
            unique_targets=len(set(r["full_target"] for r in group)),
            cites_all=sum(r["cited"]==r["offered"] for r in group))
    return comparison


def neighbors(rows):
    # Lexical diagnostic only. Exclude each example from its own nearest-neighbor search.
    subset = [r for r in rows if r["verdict"] in ("Dismissed","Allowed")]
    features = TfidfVectorizer(ngram_range=(1,2),stop_words="english").fit_transform(r["facts"] for r in subset)
    similarities = (features @ features.T).toarray()
    np.fill_diagonal(similarities,-1)
    pairs = []
    for i,r in enumerate(subset):
        nearest = subset[similarities[i].argmax()]
        j = max((j for j,s in enumerate(subset) if s["verdict"]!=r["verdict"]),key=lambda j:similarities[i,j])
        pairs.append(dict(judgment_id=r["judgment_id"],verdict=r["verdict"],nearest=nearest["judgment_id"],
                          agrees=nearest["verdict"]==r["verdict"],opposite=subset[j]["judgment_id"],
                          cosine=round(float(similarities[i,j]),4)))
    save_csv("opposite-outcomes.csv",pairs)
    return dict(agree=sum(p["agrees"] for p in pairs),total=len(pairs),
                unique_normalized_facts=len({re.sub(r"\W+"," ",r["facts"].lower()) for r in subset}))


def archived_predictions(ids):
    output = {}
    for archive,model in [("rerank-models-v1","base-instruct"),("rerank-models-v1","original-957"),
                          ("rerank-v1","structured-v3-rerank"),("reviewed-plan-v1-paired-predictions","structured-v3")]:
        name = "reviewed" if model=="structured-v3" else "rerank"
        with ZipFile(EVAL/f"{name}.zip") as packet:
            digest_value = sha256(packet.read("v3-validation-requests.jsonl")).hexdigest()
        with ZipFile(EVAL/f"{archive}.zip") as saved:
            predictions = list(map(json.loads,saved.open(model+".jsonl")))
        assert len(predictions)==273 and {r["judgment_id"] for r in predictions}==ids
        assert all(r["requests_sha256"]==digest_value for r in predictions)
        decisions = [d for r in predictions for d in json.loads(r["raw"])["dispositions"]]
        output[model] = dict(requests=len(decisions),dismissed=sum(d["verdict"]=="Dismissed" for d in decisions),
                             exact_dismissal=sum(d["verdict"]=="Dismissed" and d["remedy"]==PHRASE for d in decisions))
    return output


def main():
    manifest,tokens,validation = verify()
    records = {r["judgment_id"]:r for r in read(DATA/"case_records.jsonl")}
    rows = [characterize(m,r["messages"],records[m["judgment_id"]])
            for m,r in zip(read(DATA/"simulation_meta.jsonl"),read(DATA/"simulation_train.jsonl"),strict=True)]
    save_csv("v3-target-audit.csv",rows)
    sim = [r["messages"] for r in tokens if r["task"]=="simulation"]
    extraction = [r["messages"][-1]["content"] for r in tokens if r["task"]=="order_extraction"]
    report = dict(counts=manifest["simulation_verdict_counts"],comparison=compare(rows),neighbors=neighbors(rows),
                  multiple=sum(r["dispositions"]>1 for r in rows),
                  with_precedents=sum("PRIOR JUDGMENTS" in m[1]["content"] for m in sim),
                  explicit_request_field=sum("current_request" in m[1]["content"] for m in sim),
                  reasoning_targets=sum("legal_reasoning" in m[2]["content"] for m in sim),
                  extraction_exact_phrase=sum(PHRASE in t for t in extraction),
                  extraction_formal_orders=Counter(d["verdict"] for t in extraction for d in json.loads(t)["formal_orders"]),
                  predictions=archived_predictions(validation))
    (RUN/"v3-target-audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
