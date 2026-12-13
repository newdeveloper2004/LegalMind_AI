"""Seal common v3-format inputs and score a paired step-957 validation comparison."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from tokenizers import Tokenizer

from freeze import ARCHIVE, SPLIT, dump_rows, hash_file
from score import assessment, read_rows, verdict_bucket
from rebuild_structured_dataset import EXTRACT_SYSTEM, HEADER, SIM_SYSTEM
from judge_sim.agents.citation_guard import Sources, find_violations
from judge_sim.agents.dispositions import check_operative_details, decision_array_schema, summarize_decisions
from judge_sim.schemas import CaseInput, Disposition, Ruling, StatuteRef

HERE = Path(__file__).resolve().parent
ART = ARCHIVE / "step957-v3-run"
WEB = ARCHIVE / "step957-website-validation"
ABLATION = ARCHIVE / "step957-validation-ablation"
BASE = ARCHIVE / "step957-pilot-evaluation"
BALANCED = ARCHIVE / "step957-balanced-run/JudgeSim-Step957-Balanced-Pilot-Final.zip"
START = ART / "JudgeSim-Step957-V3-Train-Bundle.zip"
TYPES = {"remand", "transfer", "deadline", "modify", "preserve", "bail", "custody", "other_operative_action"}


def keyed(path):
    rows = read_rows(path)
    result = {item["judgment_id"]: item for item in rows}
    assert len(rows) == len(result), path
    return result


def lock_validation():
    website = json.loads((WEB / "website-local-lock.json").read_bytes())
    reviewed = json.loads((ABLATION / "ablation-lock.json").read_bytes())
    for name, expected in website["held_out_sha256"].items():
        assert hash_file(SPLIT / name) == expected == reviewed["held_out_sha256"][name]
    assert hash_file(WEB / "website-cases.jsonl") == website["cases_sha256"]
    assert hash_file(WEB / "website-remedy-targets.jsonl") == website["targets_sha256"]
    assert hash_file(ABLATION / "validation-gold-reviewed.jsonl") == reviewed["reviewed_gold_sha256"]
    cases = keyed(WEB / "website-cases.jsonl")
    targets = keyed(WEB / "website-remedy-targets.jsonl")
    gold = keyed(ABLATION / "validation-gold-reviewed.jsonl")
    tests = keyed(SPLIT / "test_meta.jsonl")
    assert len(cases) == 273 and len(tests) == 284
    assert cases.keys() == targets.keys() == gold.keys()
    assert not cases.keys() & (tests.keys() | keyed(SPLIT / "train_meta.jsonl").keys())
    return website, cases, targets, gold


def schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def extraction_schema():
    text = {"type": "string"}
    formal = schema({"scope": text, "verdict": {"enum": [
        "Allowed", "Dismissed", "Partly allowed", "Disposed with directions", "Acquitted",
    ]}, "quote": text})
    operative = {
        "type": "object", "required": ["type", "quote"], "additionalProperties": False,
        "properties": {"type": {"enum": sorted(TYPES)}, "quote": text,
                       "recipient": text, "deadline": text, "scope_evidence": text},
    }
    return schema({
        "formal_orders": {"type": "array", "maxItems": 12, "items": formal},
        "operative_actions": {"type": "array", "maxItems": 20, "items": operative},
    })


def request(jid, task, user, system, output, cap):
    return {"judgment_id": jid, "task": task, "messages": [{"role": "system", "content": system},
                                                             {"role": "user", "content": user}],
            "temperature": 0.1, "max_tokens": cap, "seed": 957, "cache_prompt": False,
            "response_format": {"type": "json_object", "schema": output}}


def prepare():
    split_lock, cases, targets, gold = lock_validation()
    train = json.loads((ART / "training-bundle-lock.json").read_bytes())
    assert hash_file(START) == train["bundle_sha256"]
    records = []
    reference_extraction = {}
    for jid, item in cases.items():
        facts = item["case"]["facts"]
        packet = item["statutes"]
        law = "\n\n".join(f"[{i}] {ref['label']}\n{ref['excerpt']}" for i, ref in enumerate(packet, 1))
        user = "CASE FACTS AND PROCEDURAL HISTORY:\n" + facts + HEADER + law + "\n\nDecide the current request."
        assert gold[jid]["order_evidence"] not in user
        results = schema({"applicable_law": {"type": "array", "maxItems": len(packet),
                "items": {"enum": list(range(1, len(packet) + 1))} if packet else {"type": "integer"}},
                "dispositions": decision_array_schema(insufficient_only=not packet)})
        records.append(request(jid, "simulation", user, SIM_SYSTEM, results, 700))
        if targets[jid]["targets"]:
            order = gold[jid]["order_evidence"]
            assert order.strip()
            records.append(request(jid, "order_extraction", "OPERATIVE ORDER:\n" + order,
                                   EXTRACT_SYSTEM, extraction_schema(), 1500))
            reference_extraction[jid] = order
    assert Counter(r["task"] for r in records) == {"simulation": 273, "order_extraction": 41}
    records.sort(key=lambda r: r["task"] != "simulation")
    requests = ART / "v3-validation-requests.jsonl"
    dump_rows(requests, records)
    with ZipFile(START) as package:
        template = package.read("checkpoint-957/chat_template.jinja")
        training_lock_sha256 = sha256(package.read("lock.json")).hexdigest()
        tok = Tokenizer.from_str(package.read("checkpoint-957/tokenizer.json").decode())
    limits = {}
    for row in records:
        tokens = sum(len(tok.encode(m["content"]).ids) for m in row["messages"]) + 45
        assert tokens + row["max_tokens"] < 4096, (row["judgment_id"], row["task"])
        limits[row["task"]] = max(tokens, limits.get(row["task"], 0))
    info = {"requests_sha256": hash_file(requests), "template_sha256": sha256(template).hexdigest(),
            "balanced_sha256": hash_file(BALANCED), "training_bundle_sha256": train["bundle_sha256"],
            "training_lock_sha256": training_lock_sha256,
            "task_counts": dict(Counter(r["task"] for r in records)),
            "max_input_tokens": limits, "test_cases_used": 0}
    with ZipFile(ART / "v3-inference.zip", "w", compression=ZIP_DEFLATED) as package:
        package.writestr("inference-lock.json", json.dumps(info, indent=2))
        package.writestr("chat_template.jinja", template)
        package.write(requests, requests.name)
    (ART / "v3-evaluation-lock.json").write_text(json.dumps({
        **info, "held_out_sha256": split_lock["held_out_sha256"],
        "extraction_cases": list(reference_extraction),
    }, indent=2) + "\n", encoding="utf8")
    print(json.dumps(info, indent=2))


def remand_score(target, drafts, decisions, facts):
    result = []
    for field, name, pattern in target["targets"]:
        def entries(items):
            if field in {"change", "preserved"}:
                return [change.get(field, "") for item in items for change in item.get("order_changes", [])]
            return [item.get(field, "") for item in items]
        def matches(values):
            return any(re.search(pattern, value, re.I) for value in values if isinstance(value, str))
        result.append({"field": field, "target": name, "raw_match": matches(entries(drafts)),
                       "final_match": matches(entries(decisions)),
                       "terms_visible_in_facts": bool(re.search(pattern, facts, re.I))})
    return result


def assess_sim(raw, case_row, target, gold):
    case = CaseInput.model_validate(case_row["case"])
    facts = case.facts
    statutes = [StatuteRef(**item, text=item["excerpt"]) for item in case_row["statutes"]]
    sources = Sources([], statutes, facts)
    reviewed = dict(gold)
    if case_row["judgment_id"] == "IHC-2024-185843":
        reviewed["core_actions"] = ["dismiss"]
    elif case_row["judgment_id"] == "IHC-2022-75658":
        reviewed["core_actions"] = []
    invalid = {"valid": False, "verdict_match": False, "verdict": "",
               "remedy_screen": "miss" if reviewed["core_actions"] else "unscored",
               "unverified_references": [], "scopes": [{"scope": s["scope"], "matched": False}
                                                        for s in reviewed["scopes"]],
               "structured": remand_score(target, [], [], facts)}
    try:
        data = json.loads(raw)
        if set(data) != {"applicable_law", "dispositions"}:
            return invalid
        law = data["applicable_law"]
        if not isinstance(law, list) or any(type(i) is not int or not 1 <= i <= len(statutes) for i in law):
            return invalid
        drafts = data["dispositions"]
        if not isinstance(drafts, list) or not 1 <= len(drafts) <= 6:
            return invalid
        decisions = [check_operative_details(Disposition.model_validate(item), facts) for item in drafts]
        verdict, remedy = summarize_decisions(decisions)
        if not law and any(d.verdict.value != "Insufficient evidence" for d in decisions):
            return invalid
        ruling = Ruling(findings_of_fact=facts, legal_reasoning="", applicable_law=" ".join(f"[{i}]" for i in law),
                        verdict=verdict, remedy=remedy, dispositions=decisions)
    except (ValueError, TypeError, KeyError, AttributeError):
        return invalid
    broad = assessment(reviewed, {"verdict": verdict, "remedy": remedy})
    return {"valid": True, "verdict_match": verdict_bucket(verdict) in target["accepted_verdicts"],
            "verdict": verdict, "remedy_screen": broad["remedy_core_screen"],
            "scopes": broad["scoped_outcomes_screen"], "unverified_references": find_violations(ruling, sources)[1],
            "structured": remand_score(target, drafts, [d.model_dump(mode="json") for d in decisions], facts),
            "dispositions": [d.model_dump(mode="json") for d in decisions],
            "applicable_law": law}


def compact(text):
    return " ".join(text.split())


def assess_extraction(raw, order, target):
    accepted = False
    actions = []
    try:
        data = json.loads(raw)
        scopes = data["formal_orders"]
        items = data["operative_actions"]
        if isinstance(scopes, list) and isinstance(items, list):
            if all(isinstance(a, dict) and isinstance(a.get("quote"), str) for a in scopes + items):
                accepted = True
                actions = items
    except (ValueError, KeyError, TypeError):
        pass
    context = compact(order)
    grounded = [a for a in actions if compact(a["quote"]) and compact(a["quote"]) in context]
    checks = []
    for field, name, pattern in target["targets"]:
        rx = re.compile(pattern, re.I)
        allowed = {"remand_to": {"remand", "transfer"}, "deadline": {"deadline"},
                   "change": {"modify"}, "preserved": {"preserve"}}[field]
        def match(item):
            quote = compact(item["quote"])
            if field in {"remand_to", "deadline"}:
                value = item.get("recipient" if field == "remand_to" else "deadline", "")
                return isinstance(value, str) and compact(value) in quote and bool(rx.search(compact(value)))
            return bool(rx.search(quote))
        checks.append({"field": field, "target": name, "reference_visible": bool(rx.search(context)),
                       "match": any(a.get("type") in allowed and match(a) for a in grounded),
                       "appeared_in_literal_quote": any(rx.search(compact(a["quote"])) for a in grounded)})
    return {"valid": accepted, "checks": checks, "literal_actions": len(grounded), "actions": len(actions)}


def summarize(items):
    simulation = [r["score"] for r in items if r["task"] == "simulation"]
    extraction = [r["score"] for r in items if r["task"] == "order_extraction"]
    structured = {}
    for row in simulation:
        for check in row["structured"]:
            counts = structured.setdefault(check["field"], Counter())
            counts["total"] += 1
            counts["matched"] += check["final_match"]
            counts["raw_matched"] += check["raw_match"]
            counts["terms_visible_in_facts"] += check["terms_visible_in_facts"]
    extract_types = {}
    for row in extraction:
        for check in row["checks"]:
            counts = extract_types.setdefault(check["field"], Counter())
            counts["all"] += 1
            counts["visible"] += check["reference_visible"]
            counts["matched_on_visible"] += check["match"] and check["reference_visible"]
            counts["within_a_literal_quote"] += check["appeared_in_literal_quote"] and check["reference_visible"]
    scopes = [scope for row in simulation for scope in row["scopes"]]
    return {
        "simulation": {"cases": len(simulation), "valid": sum(r["valid"] for r in simulation),
                       "verdict_matches": sum(r["verdict_match"] for r in simulation),
                       "verdict_distribution": Counter(r["verdict"] for r in simulation),
                       "core_remedy_screen": Counter(r["remedy_screen"] for r in simulation),
                       "cases_with_unverified_references": sum(bool(r["unverified_references"]) for r in simulation),
                       "scope_matches": sum(r["matched"] for r in scopes), "scope_total": len(scopes),
                       "structured_targets": structured},
        "order_extraction": {"cases": len(extraction), "valid": sum(r["valid"] for r in extraction),
                             "literal_actions": sum(r["literal_actions"] for r in extraction),
                             "reported_actions": sum(r["actions"] for r in extraction),
                             "targets": extract_types},
    }


def score():
    _, cases, targets, gold = lock_validation()
    evaluation = json.loads((ART / "v3-evaluation-lock.json").read_bytes())
    assert hash_file(ART / "v3-validation-requests.jsonl") == evaluation["requests_sha256"]
    with ZipFile(ART / "v3-paired-predictions.zip") as package:
        assert package.testzip() is None
        assert set(package.namelist()) == {"balanced.jsonl", "structured-v3.jsonl"}
        models = {key: [json.loads(line) for line in package.read(f"{key}.jsonl").splitlines()]
                  for key in ("balanced", "structured-v3")}
    expected = {(r["judgment_id"], r["task"]) for r in read_rows(ART / "v3-validation-requests.jsonl")}
    report = {"validation_cases": 273, "order_extraction_subset": len(evaluation["extraction_cases"]),
              "test_cases_used": 0, "models": {}}
    paired = {}
    for name, predictions in models.items():
        found = {(r["judgment_id"], r["task"]) for r in predictions}
        assert found == expected and len(found) == len(predictions)
        assert all(r["requests_sha256"] == evaluation["requests_sha256"] for r in predictions)
        assessed = []
        for row in predictions:
            jid = row["judgment_id"]
            result = (assess_sim(row["raw"], cases[jid], targets[jid], gold[jid]) if row["task"] == "simulation"
                      else assess_extraction(row["raw"], gold[jid]["order_evidence"], targets[jid]))
            assessed.append({"judgment_id": jid, "task": row["task"], "score": result})
        dump_rows(ART / f"{name}-case-scores.jsonl", assessed)
        paired[name] = {item["judgment_id"]: item["score"]["verdict_match"]
                        for item in assessed if item["task"] == "simulation"}
        report["models"][name] = summarize(assessed)
        group = Counter()
        for item in assessed:
            if item["task"] != "simulation":
                continue
            verdicts = targets[item["judgment_id"]]["accepted_verdicts"]
            label = "dismissal_accepted" if "dismissed" in verdicts else "non_dismissal"
            group[f"{label}_cases"] += 1
            group[f"{label}_matches"] += item["score"]["verdict_match"]
        report["models"][name]["simulation"]["verdict_score_by_reference_group"] = group
    balanced, v3 = paired["balanced"], paired["structured-v3"]
    report["paired_verdict_changes"] = {"fixed": sum(v3[jid] and not old for jid, old in balanced.items()),
                                       "regressed": sum(old and not v3[jid] for jid, old in balanced.items())}
    (ART / "v3-validation-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys
    {"prepare": prepare, "score": score}[sys.argv[1]]()
