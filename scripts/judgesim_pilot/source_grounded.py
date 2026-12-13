"""Build the court-order-reviewed pilot with position-independent citation labels."""
from collections import Counter
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from rebalance import ARTIFACTS, BUNDLE as BALANCED, ROOT, SPLITS, read_rows


OUTPUT = ARTIFACTS / "JudgeSim-Step957-Source-Grounded-Train-Bundle.zip"
REVIEWS = Path(__file__).with_name("source_order_reviews.json")
CORPUS = ROOT / "output/court_judgments/cleaned_judgments.jsonl.gz"
HEADER = "\n\nSTATUTE EXCERPTS:\n"
END = "\n\nDecide the case."
DISTRACTORS = (
    "CodeofCriminalProcedure1898-s497",
    "PakistanPenalCode1860-s323",
    "CodeofCivilProcedure1908-s47",
    "CodeofCivilProcedure1908-O7-r10",
)


def load_builder():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "source_builder", ROOT / "scripts/14_build_judgesim_facts_statutes.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def clean(text):
    return " ".join(text.casefold().replace("’", "'").split())


def law_excerpt(builder, section, facts, subsections=()):
    return [section.section_id, section.label,
            builder.training_excerpt(section.text, facts, subsections)]


def compose(system, facts, sources, verdict, remedy, rng):
    rng.shuffle(sources)
    law = "\n\n".join(f"[{i}] {label}\n{excerpt}"
                      for i, (_, label, excerpt, _) in enumerate(sources, 1))
    indices = [i for i, (_, _, _, positive) in enumerate(sources, 1) if positive]
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{facts}{HEADER}{law}{END}"},
        {"role": "assistant", "content": json.dumps(
            {"applicable_law": indices, "verdict": verdict, "remedy": remedy}, ensure_ascii=False
        )},
    ]}, indices


def checked_additions(builder, sections, docs, source_train, held):
    entries = []
    checked = []
    for review in json.loads(REVIEWS.read_text(encoding="utf-8")):
        jid = review["id"]
        doc = docs[jid]
        folded = clean(doc["full_text"])
        anchor = clean(review["order"])
        order_offset = folded.rfind(anchor)
        assert jid in source_train and jid not in held and order_offset >= len(folded) - 3800, jid
        meta, facts = source_train[jid]
        if added := review.get("facts_addendum"):
            assert clean(review["fact_quote"]) in folded[:order_offset], jid
            facts += "\n" + added
        assert anchor not in clean(facts), jid
        excerpts = []
        for sid, evidence, subsections, *quoted in review["law"]:
            assert clean(evidence) in folded, (jid, evidence)
            if quoted:
                label, excerpt = quoted
                assert clean(excerpt) in folded, (jid, excerpt)
                excerpts.append([sid, label, excerpt, True])
            else:
                excerpts.append([*law_excerpt(builder, sections[sid], facts, subsections), True])
        entries.append((jid, "CASE FACTS:\n" + facts, excerpts, review))
        checked.append({
            "judgment_id": jid, "family": review["family"], "source_url": doc["source_url"],
            "order_anchor": review["order"], "verdict": review["verdict"],
            "remedy": review["remedy"], "citations": [item[0] for item in excerpts],
        })
    return entries, checked


def build():
    builder = load_builder()
    lookup, sections = builder.provisions()
    rng = random.Random(957)
    balanced_audit = json.loads(BALANCED.with_suffix(".json").read_text(encoding="utf-8"))
    ids = balanced_audit["case_ids_in_training_order"]
    reviews = json.loads(REVIEWS.read_text(encoding="utf-8"))
    train = builder.split("train", 2901)
    val = builder.split("val", 273)
    test = builder.split("test", 284)
    held = val.keys() | test.keys()
    all_ids = set(ids) | {review["id"] for review in reviews} | held
    with gzip.open(CORPUS, "rt", encoding="utf-8") as stream:
        docs = {row["judgment_id"]: row for line in stream
                if (row := json.loads(line))["judgment_id"] in all_ids}
    held_facts = {builder.normalized(facts) for _, facts in (val | test).values()}
    held_docs = {builder.document_key(docs[jid]) for jid in held if jid in docs}
    held_texts = {sha256(clean(docs[jid]["full_text"]).encode()).digest() for jid in held if jid in docs}
    reviewed, checked = checked_additions(builder, sections, docs, train, held)
    for jid, _, _, _ in reviewed:
        doc = docs[jid]
        assert jid not in ids and builder.document_key(doc) not in held_docs, jid
        assert sha256(clean(doc["full_text"]).encode()).digest() not in held_texts, jid
        assert builder.normalized(train[jid][1]) not in held_facts, jid

    meta = {m["judgment_id"]: m for m in read_rows(SPLITS / "facts_statutes/train_meta.jsonl")}
    with ZipFile(BALANCED) as source:
        lock = json.loads(source.read("lock.json"))
        for name, expected in lock["held_out_sha256"].items():
            assert sha256((SPLITS / name).read_bytes()).hexdigest() == expected
        original = source.read("train.jsonl")
        assert sha256(original).hexdigest() == lock["training_files"]["train.jsonl"]
        source_rows = [json.loads(line) for line in original.splitlines()]
        assert len(source_rows) == len(ids) == 970
        system = source_rows[0]["messages"][0]["content"]
        grounded, audit, cached_mentions = [], [], {}
        for jid, row in zip(ids, source_rows, strict=True):
            doc = docs[jid]
            facts, law = row["messages"][1]["content"].removesuffix(END).split(HEADER, 1)
            bits = re.split(r"(?m)^\[\d+\] ", law)[1:]
            references = meta[jid]["statutes"]
            assert len(bits) == len(references), jid
            if jid not in cached_mentions:
                matches = lookup.find(builder.law_aliases(doc["full_text"]), doc["legal_area"])
                cached_mentions[jid] = {match.section.section_id for match in matches}
            mentioned = cached_mentions[jid]
            positives = [
                [ref["id"], *excerpt.strip().split("\n", 1), True]
                for ref, excerpt in zip(references, bits, strict=True)
                if ref["id"] in mentioned or ref.get("provenance") == "statute_quoted_in_judgment"
            ]
            if not positives:
                continue
            answer = json.loads(row["messages"][-1]["content"])
            grounded.append((jid, facts, positives, answer, False))

        # Use all verified additions, twice each. Reduce generic dismissals first.
        for _ in range(2):
            for jid, facts, law, review in reviewed:
                grounded.append((jid, facts, law, review, True))
        generic = [(i, item[0]) for i, item in enumerate(grounded)
                   if item[3]["remedy"] == "Dismiss the request."]
        rng.shuffle(generic)
        removed = {i for i, _ in generic[:max(0, len(grounded) - 970)]}
        grounded = [entry for index, entry in enumerate(grounded) if index not in removed]
        if len(grounded) < 970:
            copies = Counter(entry[0] for entry in grounded)
            refill = list({entry[0]: entry for entry in grounded}.values())
            rng.shuffle(refill)
            refill.sort(key=lambda item: item[3]["verdict"] == "Dismissed")
            for entry in refill:
                if len(grounded) == 970:
                    break
                if copies[entry[0]] < 3:
                    grounded.append(entry)
        assert len(grounded) == 970
        rng.shuffle(grounded)
        records = []
        for jid, facts, positives, target, reviewed_case in grounded:
            law = [entry.copy() for entry in positives]
            doc = docs[jid]
            if reviewed_case and jid not in cached_mentions:
                matches = lookup.find(builder.law_aliases(doc["full_text"]), doc["legal_area"])
                cached_mentions[jid] = {match.section.section_id for match in matches}
            mentioned = cached_mentions[jid]
            criminal = "criminal" in (doc["legal_area"] + " " + str(train[jid][0]["case_type"])).casefold()
            options = (target["distractors"] if reviewed_case else
                       DISTRACTORS[2:] if criminal else DISTRACTORS[:2])
            eligible = [sid for sid in options if sid not in mentioned and
                        all(sid != entry[0] for entry in positives)]
            if eligible:
                law.append([*law_excerpt(builder, sections[rng.choice(eligible)], facts), False])
            example, indices = compose(system, facts, law, target["verdict"], target["remedy"], rng)
            records.append(example)
            audit.append({
                "judgment_id": jid, "verdict": target["verdict"], "reviewed_addition": reviewed_case,
                "statute_ids": [entry[0] for entry in law], "target_indices": indices,
            })
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()
        lock["training_files"]["train.jsonl"] = sha256(data).hexdigest()
        temporary = OUTPUT.with_suffix(".zip.part")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as package:
            for info in source.infolist():
                if info.filename not in {"train.jsonl", "lock.json"}:
                    package.writestr(info, source.read(info.filename))
            package.writestr(ZipInfo("train.jsonl"), data, compress_type=ZIP_DEFLATED)
            package.writestr(ZipInfo("lock.json"), json.dumps(lock, indent=2) + "\n",
                             compress_type=ZIP_DEFLATED)
        with ZipFile(temporary) as package:
            assert package.testzip() is None
        temporary.replace(OUTPUT)
    report = {
        "rows": len(audit), "unique_cases": len({row["judgment_id"] for row in audit}),
        "verdict_counts": Counter(row["verdict"] for row in audit),
        "distractor_rows": sum(len(row["statute_ids"]) > len(row["target_indices"]) for row in audit),
        "first_source_is_a_positive": sum(1 in row["target_indices"] for row in audit),
        "held_out_overlap": len(held & {row["judgment_id"] for row in audit}),
        "bundle_sha256": sha256(OUTPUT.read_bytes()).hexdigest(),
        "reviewed_orders": checked,
        "training_rows": audit,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"training_rows", "reviewed_orders"}}))


if __name__ == "__main__":
    build()
