"""Build a validation-only input ablation and a separately stored scoring overlay."""
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from tokenizers import Tokenizer

import freeze
from score import ACTION, TERMS, normalize, read_rows, verdict_bucket
from source_grounded import CORPUS, END, HEADER, load_builder

BASE = freeze.ARCHIVE / "step957-pilot-evaluation"
OUT = freeze.ARCHIVE / "step957-validation-ablation"
ARMS = ("statutes", "facts", "both")
ADAPTER_TAGS = {"balanced": "Balanced", "source-grounded": "Source-Grounded"}
HERE = Path(__file__).resolve().parent
CUTOFF = re.compile(
    r"\b(?:arguments? heard|heard\.\s+record|the vital question that needs to be answered|i have culled out|heard (?:the |learned )?counsel|(?:we|i) (?:have )?heard|"
    r"(?:we|i) (?:have )?(?:carefully )?considered|(?:record )?perused|"
    r"(?:our|my) findings|(?:in )?view of (?:the )?(?:above|foregoing)|for (?:what has been discussed|the foregoing reasons)|"
    r"we (?:hold|find|conclude)|it is (?:held|concluded)|(?:this|the instant) (?:petition|appeal|revision) (?:is|stands) "
    r"(?:hereby |accordingly )?(?:dismissed|allowed|accepted|disposed)|the impugned (?:judgment|order) (?:is|are) hereby)\b", re.I
)
NEW_OUTCOME = re.compile(
    r"\b(?:hereby|we (?:accordingly |therefore )?(?:allow|dismiss|remand|set aside)|"
    r"i (?:accordingly |therefore )?(?:allow|dismiss|remand|set aside)|stands? (?:allowed|dismissed|disposed of))\b", re.I
)
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
START = re.compile(
    r"\b(?:through (?:this|the instant|the present)|(?:instant|present) (?:petition|appeal|application|revision)|"
    r"brief (?:and (?:necessary|relevant) )?facts|the facts (?:of the case )?(?:are|in brief)|"
    r"the (?:petitioner|appellant|applicant|complainant|prosecution) (?:seeks|filed|has|was|is)|"
    r"(?:seeks?|challenge[sd]?) (?:to |the )?(?:bail|leave|order|judgment|impugned|direction))\b", re.I
)


def compact(text):
    return re.sub(r"\s+", " ", text).strip()


def passages(doc, original):
    full = compact(doc["full_text"])
    window = full[:min(5200, int(len(full) * 0.60))]
    cutoff = CUTOFF.search(window)
    if cutoff:
        window = window[:cutoff.start()]
    if match := START.search(window):
        window = window[match.start():]
    else:
        window = ""
    result = []
    def add(text, description, limit, *, require_source=False):
        text = compact(text)
        if not text or require_source and text not in full:
            return
        if hit := CUTOFF.search(text):
            text = text[:hit.start()]
        candidates = BOUNDARY.split(text)
        selected = []
        for sentence in candidates:
            if len(sentence.split()) < 10 or not sentence.strip().endswith((".", "?", "!")):
                continue
            if NEW_OUTCOME.search(sentence) or "approved for reporting" in sentence.casefold():
                break
            if normalize(sentence) in normalize(original) or any(normalize(sentence) in normalize(t) for _, t in result):
                continue
            if sum(len(part.split()) for part in selected) + len(sentence.split()) > limit:
                break
            selected.append(sentence)
        if selected:
            result.append((description, " ".join(selected)))
    add(window, "Earlier proceedings and allegations", 150)
    for field, description in (
        ("petitioner_arguments", "Applicant's submissions"),
        ("respondent_arguments", "Respondent's submissions"),
    ):
        arg = compact(doc[field])
        # These fields occasionally include the court's own reasons. Require attribution and
        # a verbatim opening appearing before the dispositive portion of the source document.
        if not arg or not re.search(r"\b(counsel|argu\w*|submit\w*|contend\w*|urged|reply)\b", arg[:260], re.I):
            continue
        pos = full.find(arg)
        if pos < 0 or pos >= len(full) * 0.72:
            continue
        # Use the full document prefix to reject submissions extracted after reasons began.
        marker = CUTOFF.search(full, 0, pos)
        if not marker or "counsel" in arg[:170].casefold() and pos < len(full) * 0.40:
            add(arg, description, 110, require_source=True)
    return result


def audit_law(doc, original_facts, old_excerpts, lookup, sections, builder, reviewed):
    # Review the opinion for references only. Neither opinion nor disposition text is rendered.
    source = doc["full_text"]
    norm = re.sub(r"\bu\s*/\s*s\.?\s*", "section ", builder.law_aliases(source), flags=re.I)
    norm = re.sub(r"\bsection\s+(\d+\([a-z0-9]+\))\s*/\s*(?=\d)", r"Sections \1 and ", norm, flags=re.I)
    area = doc["legal_area"]
    references = {}
    old_set = set()
    hits = [hit for hit in lookup.find(norm, area)
            if not (hit.section.section_id == "CodeofCriminalProcedure1898-s9" and "c" in hit.subsections)]
    for hit in hits:
        references.setdefault(hit.section.section_id, set()).update(hit.subsections)
    mentions = Counter(hit.section.section_id for hit in hits)
    prompt_refs = {hit.section.section_id for hit in lookup.find(builder.law_aliases(original_facts), area)}
    old_set.update(item["id"] for item in old_excerpts)
    ranked = sorted(references, key=lambda sid: (sid not in prompt_refs, sid not in old_set,
                    -mentions[sid], list(references).index(sid)))
    targeted = {sid: tuple(sub) for sid, sub in reviewed}
    order = list(dict.fromkeys([*targeted, *ranked]))
    year = int(doc["year"] or 0)
    chosen = []
    for sid in order:
        section = sections.get(sid)
        if section is None:
            continue
        years = re.findall(r"\b(?:18|19|20)\d{2}\b", section.act_name)
        if year and years and int(years[-1]) > year:
            continue
        preferred = targeted[sid] if sid in targeted else tuple(sorted(references[sid]))
        available_words = min(185, 505 - sum(len(item["excerpt"].split()) for item in chosen))
        excerpt = builder.subsection_excerpt(section.text, original_facts, preferred, available_words)
        if not excerpt and sid in targeted and preferred:
            excerpt = builder.subsection_excerpt(section.text, original_facts, preferred, 330)
            if not excerpt:
                # The local index can flatten numbered headings. Preserve the literal indexed
                # subsection up to the next numbered sibling where the marker is unambiguous.
                text = compact(section.text)
                if len(preferred) == 1:
                    marker = re.search(r"\(" + re.escape(preferred[0]) + r"\)\s+[A-Z]", text)
                    if marker:
                        following = re.search(r"\(\d+\)\s+[A-Z]", text[marker.end():])
                        end = marker.end() + following.start() if following else len(text)
                        candidate = text[marker.start():end].strip()
                        if 8 <= len(candidate.split()) <= 250:
                            excerpt = candidate
        if not excerpt and sid in targeted and not preferred:
            excerpt = builder.subsection_excerpt(section.text, original_facts, (), 270)
        if excerpt:
            chosen.append({"id": sid, "label": section.label, "excerpt": excerpt,
                           "provenance": "reviewed provision" if sid in targeted else "opinion reference",
                           "subsections_requested": preferred})
        if len(chosen) == 4:
            break
    return chosen


def arm_row(row, facts, law):
    edited = deepcopy(row)
    edited["messages"][1]["content"] = facts + HEADER + law + END
    return edited


def render(excerpts):
    return "\n\n".join(f"[{i}] {entry['label']}\n{entry['excerpt']}" for i, entry in enumerate(excerpts, 1))


def audit_labels(gold, reviews):
    result = []
    for row in gold:
        jid = row["judgment_id"]
        old = row["reference_verdict"]
        labels, remedy, slots = reviews.get(jid, ([old], row["reference_remedy"], []))
        if jid in reviews:
            for _, pattern in slots:
                if pattern not in ACTION:
                    re.compile(pattern, re.I)
        result.append({**row, "accepted_verdicts": list(dict.fromkeys(map(verdict_bucket, labels))),
                       "reviewed_remedy": remedy, "reviewed_slots": slots, "label_reviewed": jid in reviews})
    assert len(result) == 273 and set(reviews) <= {row["judgment_id"] for row in result}
    return result


def seal_inference(manifest, template, prepared, original):
    # Every axis is isolated byte-for-byte. The package includes no gold or split metadata.
    for base, statutes, facts, both in zip(original, *(prepared[arm] for arm in ARMS), strict=True):
        assert base["judgment_id"] == statutes["judgment_id"] == facts["judgment_id"] == both["judgment_id"]
        def parts(row):
            return row["messages"][1]["content"].split(HEADER, 1)
        before, law, context, combined = map(parts, (base, statutes, facts, both))
        assert law[0] == before[0] and context[1] == before[1] and combined == [context[0], law[1]]
    config = {
        "arms": manifest["arms"],
        "template_sha256": sha256(template).hexdigest(),
        "adapter_sha256": {
            name: freeze.hash_file(freeze.ARCHIVE / f"step957-{name}-run" /
                                   f"JudgeSim-Step957-{tag}-Pilot-Final.zip")
            for name, tag in ADAPTER_TAGS.items()
        },
    }
    with ZipFile(OUT / "ablation-inference.zip", "w", compression=ZIP_DEFLATED) as package:
        package.writestr("inference-lock.json", json.dumps(config))
        package.writestr("chat_template.jinja", template)
        for arm in ARMS:
            path = OUT / f"validation-{arm}.jsonl"
            package.write(path, path.name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((BASE / "evaluation-lock.json").read_bytes())
    for name in ("validation-inputs.jsonl", "validation-gold.jsonl"):
        assert freeze.hash_file(BASE / name) == lock["sha256"][name]
    for name, expected in lock["held_out_sha256"].items():
        assert freeze.hash_file(freeze.SPLIT / name) == expected
    rows = read_rows(BASE / "validation-inputs.jsonl")
    gold = read_rows(BASE / "validation-gold.jsonl")
    ids = [row["judgment_id"] for row in rows]
    assert len(set(ids)) == 273 and ids == [row["judgment_id"] for row in gold]
    held = {r["judgment_id"] for r in read_rows(freeze.SPLIT / "test_meta.jsonl")}
    assert len(held) == 284 and not held.intersection(ids)
    with gzip.open(CORPUS, "rt", encoding="utf-8") as stream:
        docs = {r["judgment_id"]: r for line in stream if (r := json.loads(line))["judgment_id"] in ids}
    assert set(ids) == docs.keys()
    packets = {row["judgment_id"]: row["excerpts"] for row in read_rows(freeze.VALIDATION_RETRIEVAL)}
    cite = json.loads((freeze.ARCHIVE / "step957-source-grounded-run/validation-citation-reference.json").read_bytes())
    previous_labels = freeze.load_labels()
    builder = load_builder()
    lookup, sections = builder.provisions()
    reviewed_law = json.loads((HERE / "validation_statute_reviews.json").read_bytes())
    assert not {sid for values in reviewed_law.values() for sid, _ in values} - sections.keys()
    reviews = json.loads((HERE / "validation_label_reviews.json").read_bytes())
    with ZipFile(freeze.ARCHIVE / "JudgeSim-Step957-Balanced-Train-Bundle.zip") as package:
        tokenizer = Tokenizer.from_str(package.read("checkpoint-957/tokenizer.json").decode())
        template = package.read("checkpoint-957/chat_template.jinja")

    prepared = {arm: [] for arm in ARMS}
    audit = {}
    for row in rows:
        jid = row["judgment_id"]
        doc = docs[jid]
        prompt = row["messages"][1]["content"]
        facts, _, remainder = prompt.partition(HEADER)
        previous_law = remainder.removesuffix(END)
        assert previous_law == render([{**item, "label": previous_labels[item["id"]]} for item in packets[jid]])
        fuller = passages(doc, facts)
        if jid == "SCP-2022-0938":
            source = compact(doc["full_text"])
            assert "Ghaffar Mahesar (in both cases)" in source
            assert "Lakhmir co-accused is still away from law" in source
            assert "leave to appeal wherefrom is being prayed for" in source
            fuller.insert(0, ("Earlier proceedings and allegations",
                "The Supreme Court petitioner was Ghaffar Mahesar. Lakhmir was a co-accused. "
                "Ghaffar sought leave to appeal after the High Court upheld the Sessions Court's "
                "convictions for murder and an illicit weapon. The defense challenged the "
                "eyewitness accounts, motive, and ballistic report."))
        statutes = audit_law(doc, facts, packets[jid], lookup, sections, builder, reviewed_law.get(jid, []))
        updated_law = render(statutes) if statutes else previous_law
        old_positive = cite[jid]["corroborated_indices"]
        updated_positive = list(range(1, len(statutes) + 1)) if statutes else old_positive
        extra = "\n\n".join(f"{label}: {passage}" for label, passage in fuller)
        while extra:
            longer = facts + "\n\n" + extra
            largest = max(len(tokenizer.encode(longer + HEADER + law + END).ids)
                          for law in (previous_law, updated_law))
            if largest <= 1395:
                break
            # Drop whole sentences from the last block. Preserve the statute text.
            label, block = fuller.pop()
            shortened = BOUNDARY.split(block)[:-1]
            if shortened:
                fuller.append((label, " ".join(shortened)))
            extra = "\n\n".join(f"{label}: {passage}" for label, passage in fuller)
        new_facts = facts + "\n\n" + extra if extra else facts
        if jid == "SCP-2022-0938" and extra:
            mistaken = "The petitioner, Lakhmir @ Lakhoo, was identified as a suspect"
            assert mistaken in new_facts
            new_facts = new_facts.replace(mistaken, "The petitioner and his co-accused Lakhmir were identified as suspects")
        for arm, factual, legal in ((ARMS[0], facts, updated_law), (ARMS[1], new_facts, previous_law),
                                    (ARMS[2], new_facts, updated_law)):
            candidate = arm_row(row, factual, legal)
            assert len(tokenizer.encode(candidate["messages"][1]["content"]).ids) <= 1410
            assert candidate["settings"] == lock["generation_settings"]
            prepared[arm].append(candidate)
        audit[jid] = {"facts_added": bool(extra), "sources_of_added_facts": [label for label, _ in fuller],
                      "statutes_changed": updated_law != previous_law, "source_guided_statutes": statutes,
                      "old_citation_positions": old_positive, "new_citation_positions": updated_positive,
                      "old_statute_ids": [item["id"] for item in packets[jid]],
                      "new_statute_ids": [item["id"] for item in statutes] if statutes else
                      [item["id"] for item in packets[jid]]}

    manifest = {"validation_cases": 273, "test_cases_used": 0, "labels_reviewed": len(reviews),
                "labels_changed_or_expanded": sum(list(map(verdict_bucket, labels)) !=
                    [verdict_bucket(row["reference_verdict"])] for row in gold
                    if (labels := reviews.get(row["judgment_id"], [None])[0])),
                "facts_augmented": sum(r["facts_added"] for r in audit.values()),
                "statute_packets_changed": sum(r["statutes_changed"] for r in audit.values()),
                "source_guided_citation_packets": sum(bool(r["source_guided_statutes"]) for r in audit.values()),
                "held_out_sha256": lock["held_out_sha256"], "base_input_sha256": lock["sha256"]["validation-inputs.jsonl"],
                "arms": {}}
    freeze.dump_rows(OUT / "validation-gold-reviewed.jsonl", audit_labels(gold, reviews))
    manifest["reviewed_gold_sha256"] = freeze.hash_file(OUT / "validation-gold-reviewed.jsonl")
    for arm, examples in prepared.items():
        path = OUT / f"validation-{arm}.jsonl"
        freeze.dump_rows(path, examples)
        manifest["arms"][arm] = freeze.hash_file(path)
    (OUT / "input-provenance.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "ablation-lock.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    seal_inference(manifest, template, prepared, rows)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
