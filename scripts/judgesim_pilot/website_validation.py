"""Prepare and score the exact grounded website model requests for the 273 validation cases."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import freeze
from score import actions, normalize, read_rows, verdict_bucket
from source_grounded import HEADER, ROOT

from judge_sim.agents.citation_guard import Sources, find_violations
from judge_sim.agents.judge_agent import JudgeSimulatorAgent
from judge_sim.agents.precedent_agent import build_query
from judge_sim.llm.backends import LLMError, OpenAICompatLLM
from judge_sim.retrieval.statutes import StatuteIndex, load_constitution
from judge_sim.schemas import CaseInput, Outcome, OutcomePrediction, StatuteRef

ARCHIVE = freeze.ARCHIVE
OUT = ARCHIVE / "step957-website-validation"
BASE = ARCHIVE / "step957-pilot-evaluation"
ABE = ARCHIVE / "step957-validation-ablation"
ROOT_TARGETS = Path(__file__).with_name("website_remedy_targets.json")
INDEX = ARCHIVE / "kaggle-sbert/extracted/index"
PREDICTION = OutcomePrediction(label=Outcome.UNKNOWN, confidence=0, probabilities={}, method="validation")


class CapturedRequest(RuntimeError):
    pass


class WebsiteBackend(OpenAICompatLLM):
    name = "openai-compatible:balanced"

    def __init__(self, raw=None):
        self.raw = raw

    def complete_structured(self, system, user, schema, max_tokens):
        self.request = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0.1, "seed": 957, "cache_prompt": False,
            "response_format": {"type": "json_object", "schema": schema}, "repeat_penalty": 1.12,
            "repeat_last_n": 128,
        }
        if self.raw is None:
            raise CapturedRequest
        return self.raw


def lock_split():
    lock = json.loads((BASE / "evaluation-lock.json").read_bytes())
    for name, h in lock["held_out_sha256"].items():
        assert freeze.hash_file(freeze.SPLIT / name) == h
    for name in ("validation-inputs.jsonl", "validation-gold.jsonl"):
        assert freeze.hash_file(BASE / name) == lock["sha256"][name]
    val = read_rows(BASE / "validation-inputs.jsonl")
    ids = {r["judgment_id"] for r in val}
    test_ids = {r["judgment_id"] for r in read_rows(freeze.SPLIT / "test_meta.jsonl")}
    assert len(val) == len(ids) == 273 and len(test_ids) == 284 and ids.isdisjoint(test_ids)
    return lock, val


def make_agent(backend):
    judge = JudgeSimulatorAgent(backend)
    judge.grounded_rulings = True
    judge.max_tokens = 1100
    return judge


def prepare():
    lock, rows = lock_split()
    OUT.mkdir(parents=True, exist_ok=True)
    packets = {r["judgment_id"]: r for r in read_rows(freeze.VALIDATION_RETRIEVAL)}
    sections = load_constitution(ROOT / "output/constitution/constitution_articles.csv")
    index = StatuteIndex.load(INDEX, sections)
    cases = []
    requests = []
    for row in rows:
        jid = row["judgment_id"]
        facts = row["messages"][1]["content"].split(HEADER, 1)[0].removeprefix("CASE FACTS:\n")
        area = packets[jid]["area"]
        case = CaseInput(facts=facts, legal_area=area, as_of_year=int(jid.split("-")[1]))
        statutes = index.search_grounded(case, build_query(case), [], 4)
        backend = WebsiteBackend()
        try:
            make_agent(backend).run(case, Sources([], statutes, case.facts), PREDICTION)
        except CapturedRequest:
            pass
        else:
            raise AssertionError("Grounded website request was not captured")
        requests.append({"judgment_id": jid, **backend.request})
        cases.append({"judgment_id": jid, "case": case.model_dump(mode="json"),
                      "statutes": [s.model_dump(mode="json", exclude={"text"}) for s in statutes]})
    # Targets are local-only. The GPU input contains the website requests and generation schemas.
    reviews = json.loads((ABE / "ablation-lock.json").read_bytes())
    reviewed = ABE / "validation-gold-reviewed.jsonl"
    assert freeze.hash_file(reviewed) == reviews["reviewed_gold_sha256"]
    targets = json.loads(ROOT_TARGETS.read_bytes())
    assert targets.keys() <= {r["judgment_id"] for r in rows}
    for entries in targets.values():
        for field, name, pattern in entries:
            assert field in {"remand_to", "deadline", "change", "preserved"}
            re.compile(pattern, re.I)
    rich = []
    for ref in read_rows(reviewed):
        jid = ref["judgment_id"]
        rich.append({"judgment_id": jid, "accepted_verdicts": ref["accepted_verdicts"],
                     "reference_remedy": ref["reviewed_remedy"], "targets": targets.get(jid, [])})
    freeze.dump_rows(OUT / "website-requests.jsonl", requests)
    freeze.dump_rows(OUT / "website-cases.jsonl", cases)
    freeze.dump_rows(OUT / "website-remedy-targets.jsonl", rich)
    old_archive = ARCHIVE / "JudgeSim-Step957-Balanced-Train-Bundle.zip"
    with ZipFile(old_archive) as package:
        template = package.read("checkpoint-957/chat_template.jinja")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_str(package.read("checkpoint-957/tokenizer.json").decode())
    max_prompt = max(sum(len(tok.encode(m["content"]).ids) for m in row["messages"]) for row in requests)
    assert max_prompt + 1100 + 64 < 4096, max_prompt
    run_lock = {
        "requests_sha256": freeze.hash_file(OUT / "website-requests.jsonl"),
        "template_sha256": sha256(template).hexdigest(),
        "adapter_sha256": freeze.hash_file(ARCHIVE / "step957-balanced-run/JudgeSim-Step957-Balanced-Pilot-Final.zip"),
        "validation_cases": 273, "test_cases_used": 0, "max_input_tokens": max_prompt,
    }
    with ZipFile(OUT / "website-inference.zip", "w", compression=ZIP_DEFLATED) as package:
        package.writestr("website-inference-lock.json", json.dumps(run_lock, indent=2))
        package.writestr("chat_template.jinja", template)
        package.write(OUT / "website-requests.jsonl", "website-requests.jsonl")
    (OUT / "website-local-lock.json").write_text(json.dumps({
        **run_lock, "held_out_sha256": lock["held_out_sha256"],
        "targets_sha256": freeze.hash_file(OUT / "website-remedy-targets.jsonl"),
        "cases_sha256": freeze.hash_file(OUT / "website-cases.jsonl"),
    }, indent=2) + "\n", encoding="utf8")
    print(json.dumps({**run_lock, "cases_with_statutes": sum(bool(c["statutes"]) for c in cases),
                      "structured_target_cases": sum(bool(c["targets"]) for c in rich),
                      "structured_target_fields": Counter(t[0] for c in rich for t in c["targets"])}, indent=2))


def score():
    lock, rows = lock_split()
    run_lock = json.loads((OUT / "website-local-lock.json").read_bytes())
    assert lock["held_out_sha256"] == run_lock["held_out_sha256"]
    assert freeze.hash_file(OUT / "website-remedy-targets.jsonl") == run_lock["targets_sha256"]
    assert freeze.hash_file(OUT / "website-cases.jsonl") == run_lock["cases_sha256"]
    raw = read_rows(OUT / "website-balanced-predictions.jsonl")
    assert [r["judgment_id"] for r in raw] == [r["judgment_id"] for r in rows]
    assert all(r["requests_sha256"] == run_lock["requests_sha256"] and "raw" in r for r in raw)
    targets = {r["judgment_id"]: r for r in read_rows(OUT / "website-remedy-targets.jsonl")}
    prev = json.loads((ABE / "input-provenance.json").read_bytes())
    old_citations = json.loads((ARCHIVE / "step957-source-grounded-run/validation-citation-reference.json").read_bytes())
    counts = Counter()
    slots = {}
    results = []
    for case_row, prediction in zip(read_rows(OUT / "website-cases.jsonl"), raw, strict=True):
        jid = case_row["judgment_id"]
        assert jid == prediction["judgment_id"]
        target = targets[jid]
        case = CaseInput.model_validate(case_row["case"])
        statutes = [StatuteRef(**item, text=item["excerpt"]) for item in case_row["statutes"]]
        ids = {s.section_id for s in statutes}
        previous_ids = set(prev[jid]["old_statute_ids"])
        sources = Sources([], statutes, case.facts)
        relevant = {item["id"] for item in prev[jid]["source_guided_statutes"]}
        if relevant:
            counts["source_guided_coverage_denominator"] += 1
            counts["old_packets_hit_any_source_guided"] += bool(relevant & previous_ids)
            counts["website_packets_hit_any_source_guided"] += bool(relevant & ids)
            counts["old_source_guided_hits"] += len(relevant & previous_ids)
            counts["website_source_guided_hits"] += len(relevant & ids)
            counts["source_guided_total_provisions"] += len(relevant)
        counts["old_packets_with_court_text_mention"] += bool(old_citations[jid]["corroborated_indices"])
        counts["website_packets_nonempty"] += bool(ids)
        counts["website_excerpts"] += len(ids)
        counts["old_excerpts"] += len(previous_ids)
        try:
            ruling = make_agent(WebsiteBackend(prediction["raw"])).run(case, sources, PREDICTION)
        except LLMError:
            ruling = None
        violations = find_violations(ruling, sources)[1] if ruling else []
        try:
            raw_decisions = json.loads(prediction["raw"]).get("dispositions", [])
        except (ValueError, TypeError, AttributeError):
            raw_decisions = []
        raw_decisions = [item for item in raw_decisions if isinstance(item, dict)]
        for field in ("remand_to", "deadline", "order_changes"):
            counts[f"model_populated_{field}_cases"] += any(item.get(field) for item in raw_decisions)
        counts["website_parser_accepted"] += ruling is not None
        counts["generation_hit_token_cap"] += prediction.get("finish_reason") == "length"
        counts["unverified_references"] += bool(violations)
        counts["website_verdict_matches"] += bool(ruling and verdict_bucket(ruling.verdict) in target["accepted_verdicts"])
        counts["website_verdict_matches_with_clean_citations"] += bool(
            ruling and not violations and verdict_bucket(ruling.verdict) in target["accepted_verdicts"])
        counts["insufficient_evidence"] += bool(ruling and ruling.verdict == "Insufficient evidence")
        counts["dismissed"] += bool(ruling and ruling.verdict == "Dismissed")
        if target["targets"]:
            counts["cases_with_structured_targets"] += 1
        checks = []
        for field, name, pattern in target["targets"]:
            match = re.compile(pattern, re.I)
            if field in {"change", "preserved"}:
                values = [getattr(item, field) for d in ruling.dispositions for item in d.order_changes] if ruling else []
            else:
                values = [getattr(d, field) for d in ruling.dispositions] if ruling else []
            record = slots.setdefault(field, Counter())
            record["targets"] += 1
            hit = any(match.search(text) for text in values)
            record["matches"] += hit
            record["nonempty"] += any(bool(s.strip()) for s in values)
            if field in {"change", "preserved"}:
                raw_values = [entry.get(field) for d in raw_decisions for entry in (d.get("order_changes") or [])
                              if isinstance(entry, dict)]
            else:
                raw_values = [d.get(field) for d in raw_decisions]
            record["model_populated"] += any(isinstance(value, str) and value.strip() for value in raw_values)
            if field in {"remand_to", "deadline"}:
                # Approximation of whether the reference's literal terms were visible to the model.
                visible = bool(match.search(case.facts))
                record["terms_visible_in_facts"] += visible
                record["matches_when_visible_in_facts"] += visible and hit
            checks.append({"field": field, "name": name, "matched": hit})
        counts["cases_matching_all_structured_targets"] += bool(checks) and all(i["matched"] for i in checks)
        results.append({"judgment_id": jid, "ruling": ruling.model_dump(mode="json") if ruling else None,
                        "unverified_references_before_retry": violations, "target_checks": checks, "statute_ids": sorted(ids)})
    freeze.dump_rows(OUT / "website-balanced-scores.jsonl", results)
    baseline = json.loads((ABE / "validation-ablation-summary.json").read_bytes())["models"]["balanced"]
    stats = {"validation_cases": 273, "test_cases_used": 0, **counts, "structured_targets": slots,
             "prior_balanced_reviewed_headline": {k: v["reviewed_verdict_matches"] for k, v in baseline.items()}}
    (OUT / "website-validation-summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import sys
    {"prepare": prepare, "score": score}[sys.argv[1]]()
