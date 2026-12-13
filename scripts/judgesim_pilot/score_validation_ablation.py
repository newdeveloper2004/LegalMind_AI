"""Score saved JudgeSim pilots and ablations against original and reviewed targets."""
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

from freeze import ARCHIVE, hash_file
from score import ACTION, TERMS, assessment, normalize, read_rows, verdict_bucket

OUT = ARCHIVE / "step957-validation-ablation"
ARMS = ("baseline", "statutes", "facts", "both")
MODELS = ("balanced", "source-grounded")
BASE = ARCHIVE / "step957-pilot-evaluation"
USES_NEW_LAW = {"statutes", "both"}


def load_prediction(text):
    rows = [json.loads(line) for line in text.splitlines()]
    result = {r["judgment_id"]: r for r in rows}
    if len(rows) != 273 or len(result) != 273 or any(row.get("request_error") for row in rows):
        raise ValueError("Incomplete validation predictions")
    return result


def evaluate(model, arm, golden, provenance, manifest, raw, prompts):
    predicted = load_prediction(raw)
    expected = manifest["base_input_sha256"] if arm == "baseline" else manifest["arms"][arm]
    assert predicted.keys() == golden.keys() == prompts.keys()
    assert all(row["validation_inputs_sha256"] == expected for row in predicted.values())
    if arm != "baseline":
        assert all(row["model"] == model for row in predicted.values())
    items = {}
    for jid, gold in golden.items():
        prediction = predicted[jid]
        ruling = prediction.get("ruling")
        if ruling is None:
            try:
                decoded = json.loads(prediction.get("raw", ""))
            except (ValueError, TypeError):
                decoded = None
            decoded = decoded if isinstance(decoded, dict) else {}
            ruling = {key: decoded[key] if isinstance(decoded.get(key), str) else ""
                      for key in ("verdict", "remedy")}
        verdict = verdict_bucket(ruling["verdict"])
        remedy = ruling["remedy"]
        v1 = assessment(gold, ruling)
        corrected = dict(gold)
        facts = prompts[jid]["messages"][1]["content"].split("\n\nSTATUTE EXCERPTS:\n", 1)[0]
        corrected["prompt_terms"] = [normalize(term) for term in TERMS.findall(facts)]
        if jid == "IHC-2024-185843":
            corrected["core_actions"] = ["dismiss"]
        if jid == "IHC-2022-75658":
            corrected["core_actions"] = []
        v2 = assessment(corrected, ruling)
        slot_matches = {}
        for name, pattern in gold["reviewed_slots"]:
            # This screen detects the named action or field in the remedy. It does not
            # prove that every action and quantity is attached to the right party.
            expression = ACTION[pattern] if pattern in ACTION else re.compile(pattern, re.I)
            slot_matches[name] = bool(expression.search(remedy))
        law = provenance[jid]
        expected_refs = set(law["new_citation_positions"] if arm in USES_NEW_LAW else law["old_citation_positions"])
        citations = ruling.get("applicable_law", []) if prediction.get("ruling") else []
        provided = len(law["new_statute_ids"] if arm in USES_NEW_LAW else law["old_statute_ids"])
        valid = {i for i in citations if 1 <= i <= provided}
        items[jid] = {
            "locked_verdict_match": v1["verdict_match"],
            "reviewed_verdict_match": verdict in gold["accepted_verdicts"],
            "locked_remedy_screen": v1["remedy_core_screen"], "reviewed_remedy_screen": v2["remedy_core_screen"],
            "legacy_scope_matches": [s["matched"] for s in v2["scoped_outcomes_screen"]],
            "reviewed_remedy_slot_matches": slot_matches,
            "decision": verdict,
            "invalid_output": bool(prediction.get("invalid_output")),
            "unsupported_specific_terms": v2["unsupported_specific_terms_screen"],
            "corroborated_citations_selected": len(expected_refs & valid),
            "citations_selected_on_covered_case": len(valid) if expected_refs else 0,
            "corroborated_citations_offered": len(expected_refs),
            "out_of_range_citation": any(index not in valid for index in citations),
            "selected_every_excerpt": bool(provided and len(valid) == provided),
        }
    return items


def summary(items, golden):
    values = list(items.values())
    audited = [r for r in values if r["reviewed_remedy_slot_matches"]]
    by_class = {}
    for key in ("remanded", "order modified", "allowed", "dismissed"):
        group = [r for jid, r in items.items() if verdict_bucket(golden[jid]["reference_verdict"]) == key]
        by_class[key] = {"cases": len(group), "locked_verdict_matches": sum(r["locked_verdict_match"] for r in group),
                         "reviewed_verdict_matches": sum(r["reviewed_verdict_match"] for r in group)}
    targets = [r for jid, r in items.items() if verdict_bucket(golden[jid]["reference_verdict"]) in
               {"remanded", "order modified"} and golden[jid]["reviewed_slots"]
               and jid not in {"IHC-2024-185843", "IHC-2022-75658"}]
    return {
        "cases": len(items), "schema_valid": sum(not r["invalid_output"] for r in values),
        "locked_verdict_matches": sum(r["locked_verdict_match"] for r in values),
        "reviewed_verdict_matches": sum(r["reviewed_verdict_match"] for r in values),
        "locked_remedy_screen": Counter(r["locked_remedy_screen"] for r in values),
        "reviewed_remedy_screen": Counter(r["reviewed_remedy_screen"] for r in values),
        "legacy_scope_slots_matched": sum(sum(r["legacy_scope_matches"]) for r in values),
        "legacy_scope_slots": sum(len(r["legacy_scope_matches"]) for r in values),
        "reviewed_remedy_slots_matched": sum(sum(r["reviewed_remedy_slot_matches"].values()) for r in audited),
        "reviewed_remedy_slots": sum(len(r["reviewed_remedy_slot_matches"]) for r in audited),
        "reviewed_remedy_cases_all_slots_matched": sum(all(r["reviewed_remedy_slot_matches"].values()) for r in audited),
        "reviewed_remedy_cases": len(audited),
        "remand_modified_cases_all_slots_matched": sum(all(r["reviewed_remedy_slot_matches"].values()) for r in targets),
        "remand_modified_reviewed_cases": len(targets),
        "by_locked_case_class": by_class,
        "predicted_dismissed": sum(r["decision"] == "dismissed" for r in values),
        "cases_with_terms_absent_from_facts": sum(bool(r["unsupported_specific_terms"]) for r in values),
        "citation_screen": {
            "cases_with_corroborated_excerpts": sum(bool(r["corroborated_citations_offered"]) for r in values),
            "corroborated_citations_selected": sum(r["corroborated_citations_selected"] for r in values),
            "citations_selected_on_covered_cases": sum(r["citations_selected_on_covered_case"] for r in values),
            "corroborated_citations_offered": sum(r["corroborated_citations_offered"] for r in values),
            "selected_every_excerpt_cases": sum(r["selected_every_excerpt"] for r in values),
            "out_of_range_cases": sum(r["out_of_range_citation"] for r in values),
        },
    }


def differences(original, comparison):
    count = Counter((r["reviewed_verdict_match"], comparison[jid]["reviewed_verdict_match"])
                    for jid, r in original.items())
    return {"fixed": count[(False, True)], "regressed": count[(True, False)],
            "both_correct": count[(True, True)], "neither_correct": count[(False, False)]}


def main():
    artifact = OUT / "validation-ablation-predictions.zip"
    manifest = json.loads((OUT / "ablation-lock.json").read_bytes())
    goldfile = OUT / "validation-gold-reviewed.jsonl"
    assert hash_file(goldfile) == manifest["reviewed_gold_sha256"]
    golden = {row["judgment_id"]: row for row in read_rows(goldfile)}
    provenance = json.loads((OUT / "input-provenance.json").read_bytes())
    summary_out = {"validation_cases": 273, "test_cases_used": 0,
                   "labels_reviewed": manifest["labels_reviewed"],
                   "labels_changed_or_expanded": manifest["labels_changed_or_expanded"],
                   "models": {}}
    scored = {}
    for model in MODELS:
        scored[model] = {}
        summary_out["models"][model] = {}
        for arm in ARMS if artifact.exists() else ("baseline",):
            if arm == "baseline":
                path = ARCHIVE / f"step957-{model}-run" / "comparison/step-957-pilot.jsonl"
                raw = path.read_text(encoding="utf-8")
                inputs = BASE / "validation-inputs.jsonl"
            else:
                with ZipFile(artifact) as package:
                    assert set(package.namelist()) == {f"{m}-{a}.jsonl" for m in MODELS for a in ARMS[1:]}
                    raw = package.read(f"{model}-{arm}.jsonl").decode()
                inputs = OUT / f"validation-{arm}.jsonl"
            prompts = {row["judgment_id"]: row for row in read_rows(inputs)}
            cases = evaluate(model, arm, golden, provenance, manifest, raw, prompts)
            scored[model][arm] = cases
            totals = summary_out["models"][model][arm] = summary(cases, golden)
            if arm != "baseline":
                totals["paired_reviewed_verdict_changes_from_baseline"] = differences(scored[model]["baseline"], cases)
                fact_change = arm in {"facts", "both"}
                statute_change = arm in USES_NEW_LAW
                unchanged = [jid for jid, entry in provenance.items()
                             if not (fact_change and entry["facts_added"]
                                     or statute_change and entry["statutes_changed"])]
                totals["cases_with_unchanged_input"] = len(unchanged)
                totals["paired_reviewed_verdict_changes_on_unchanged_inputs"] = differences(
                    {jid: scored[model]["baseline"][jid] for jid in unchanged}, cases)
    if artifact.exists():
        summary_out["predictions_sha256"] = hash_file(artifact)
    dest = OUT / ("validation-ablation-summary.json" if artifact.exists() else "baseline-rescoring.json")
    dest.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    if artifact.exists():
        (OUT / "case-scores.json").write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
    for model, frames in summary_out["models"].items():
        for arm, result in frames.items():
            print(model, arm, result["locked_verdict_matches"], result["reviewed_verdict_matches"],
                  result["reviewed_remedy_slots_matched"], result["reviewed_remedy_cases_all_slots_matched"],
                  result.get("paired_reviewed_verdict_changes_from_baseline", ""))
    print(dest)


if __name__ == "__main__":
    main()
