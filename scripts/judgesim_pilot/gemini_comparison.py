"""Compare Gemini Flash-Lite on the website's 41 cases with structured remedy targets."""
from collections import Counter
from statistics import median
import getpass
import json
import os
from pathlib import Path
import re
import sys
import time

import httpx

from website_validation import (OUT, PREDICTION, CaseInput, Sources, StatuteRef, WebsiteBackend,
                                find_violations, freeze, lock_split, make_agent, read_rows, verdict_bucket)
from judge_sim.llm.backends import LLMError

MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
RAW = OUT / "gemini-flash-lite-predictions.jsonl"


def keyed(path):
    return {item["judgment_id"]: item for item in read_rows(path)}


def compatible(schema):
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in {"minLength", "maxLength"}:
            continue
        if key == "const":
            if isinstance(value, list):
                result.update({"type": "array", "items": {"type": "string"}, "minItems": 0, "maxItems": 0})
            else:
                result.update({"type": "string", "enum": [value]})
        elif key == "properties":
            result[key] = {name: compatible(shape) for name, shape in value.items()}
            result["propertyOrdering"] = list(value)
        elif key == "items":
            result[key] = compatible(value)
        else:
            result[key] = value
    return result


class GeminiUnavailable(RuntimeError):
    pass


def query(client, request, secret, *, relax_facts_schema=False):
    system, facts = [r["content"] for r in request["messages"]]
    schema = compatible(request["response_format"]["schema"])
    if relax_facts_schema:
        # Preserve the exact copy instruction and local website parser check.
        # Avoid applying a long singleton enum to the copied case-facts field at the provider.
        schema["properties"]["findings_of_fact"] = {"type": "string"}
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": facts}]}],
        "generationConfig": {
            "temperature": request["temperature"], "maxOutputTokens": request["max_tokens"],
            "thinkingConfig": {"thinkingLevel": "MINIMAL"}, "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        },
    }
    for attempt in range(3):
        begin = time.monotonic()
        try:
            resp = client.post(URL, json=payload)
        except httpx.TransportError as exc:
            raise RuntimeError(f"Gemini connection failed ({type(exc).__name__}).") from None
        elapsed = time.monotonic() - begin
        if resp.status_code in {429, 503} and attempt < 2:
            try:
                info = next((item["retryDelay"] for item in resp.json()["error"].get("details", [])
                             if "retryDelay" in item), "")
                pause = min(60.0, max(12.0, float(info.rstrip("s")) + 1)) if info else 18.0
            except (TypeError, ValueError, KeyError):
                pause = 18.0
            time.sleep(pause)
            continue
        if not resp.is_success:
            try:
                detail = str(resp.json()["error"]["message"]).replace(secret, "[redacted]")[:450]
            except (ValueError, TypeError, KeyError):
                detail = resp.reason_phrase
            error = GeminiUnavailable if resp.status_code == 503 else RuntimeError
            raise error(f"Gemini request failed with HTTP {resp.status_code}. {detail}")
        data = resp.json()
        candidate = next(iter(data.get("candidates", [])), {})
        raw = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", [])
                      if not p.get("thought"))
        return {"raw": raw, "finish_reason": candidate.get("finishReason"),
                "usage": data.get("usageMetadata", {}), "latency_seconds": round(elapsed, 3),
                "model_version": data.get("modelVersion"),
                "facts_checked_locally_only": relax_facts_schema}
    raise AssertionError("Gemini retry loop did not terminate")


def load_inputs():
    lock_split()
    lock = json.loads((OUT / "website-local-lock.json").read_bytes())
    for label, name in (("requests", "website-requests.jsonl"), ("targets", "website-remedy-targets.jsonl"),
                        ("cases", "website-cases.jsonl")):
        assert freeze.hash_file(OUT / name) == lock[f"{label}_sha256"]
    targets = {jid: row for jid, row in keyed(OUT / "website-remedy-targets.jsonl").items() if row["targets"]}
    assert len(targets) == 41
    return lock, targets


def generate(relax_facts_schema=False):
    lock, targets = load_inputs()
    requests = keyed(OUT / "website-requests.jsonl")
    completed = keyed(RAW) if RAW.exists() else {}
    if not completed.keys() <= targets.keys() or any(row["requests_sha256"] != lock["requests_sha256"]
                                                     for row in completed.values()):
        raise ValueError("A saved response is outside the locked cohort")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        key = getpass.getpass("Gemini API key: ").strip()
    if not key:
        raise RuntimeError("No Gemini API key was provided.")
    with httpx.Client(headers={"x-goog-api-key": key}, timeout=65, follow_redirects=False) as client:
        with RAW.open("a", encoding="utf8", newline="\n") as stream:
            missing = [jid for jid in targets if jid not in completed]
            for attempt in range(2):
                if not missing:
                    break
                deferred = []
                consecutive_errors = 0
                for jid in missing:
                    try:
                        result = query(client, requests[jid], key, relax_facts_schema=relax_facts_schema)
                    except GeminiUnavailable:
                        deferred.append(jid)
                        consecutive_errors += 1
                        print(f"Gemini is temporarily unavailable for {jid}.", flush=True)
                        if consecutive_errors >= 4:
                            raise RuntimeError("Gemini returned HTTP 503 for four consecutive cases. Saved successful responses.")
                        continue
                    consecutive_errors = 0
                    row = {"judgment_id": jid, "requests_sha256": lock["requests_sha256"], **result}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed[jid] = row
                    if len(completed) in {1, 10, 20, 30, 41}:
                        print(f"Saved {len(completed)}/41 Gemini responses.", flush=True)
                    time.sleep(1.0)
                missing = deferred
            if missing:
                raise RuntimeError(f"Gemini remained unavailable for {len(missing)} cases. Saved the rest.")


def assess(raw, case_row, target):
    case = CaseInput.model_validate(case_row["case"])
    statutes = [StatuteRef(**item, text=item["excerpt"]) for item in case_row["statutes"]]
    sources = Sources([], statutes, case.facts)
    try:
        ruling = make_agent(WebsiteBackend(raw or "{}")).run(case, sources, PREDICTION)
    except LLMError:
        ruling = None
    violations = find_violations(ruling, sources)[1] if ruling else []
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        decoded = {}
    drafts = decoded.get("dispositions", []) if isinstance(decoded, dict) else []
    drafts = [d for d in drafts if isinstance(d, dict)] if isinstance(drafts, list) else []
    checks = []
    for field, name, pattern in target["targets"]:
        if field in {"change", "preserved"}:
            values = [getattr(change, field) for d in ruling.dispositions for change in d.order_changes] if ruling else []
        else:
            values = [getattr(d, field) for d in ruling.dispositions] if ruling else []
        if field in {"change", "preserved"}:
            proposed = [change.get(field) for draft in drafts
                        for change in (draft.get("order_changes") or []) if isinstance(change, dict)]
        else:
            proposed = [d.get(field) for d in drafts]
        matches = [s for s in values if re.search(pattern, s, re.I)]
        raw_matches = any(isinstance(s, str) and re.search(pattern, s, re.I) for s in proposed)
        checks.append({"field": field, "target": name, "matched": bool(matches), "values": values,
                       "matched_before_guard": raw_matches,
                       "target_terms_visible_in_facts": bool(re.search(pattern, case.facts, re.I))})
    return {
        "accepted": ruling is not None, "headline": ruling.verdict if ruling else "",
        "verdict_match": bool(ruling and verdict_bucket(ruling.verdict) in target["accepted_verdicts"]),
        "violations": violations, "targets": checks,
        "dispositions": [d.model_dump(mode="json") for d in ruling.dispositions] if ruling else [],
    }


def score(allow_partial=False):
    lock, targets = load_inputs()
    existing = keyed(OUT / "website-balanced-predictions.jsonl")
    gemini = keyed(RAW)
    if not gemini or not gemini.keys() <= targets.keys():
        raise ValueError("Gemini outputs are empty or outside the requested validation cohort")
    missing = list(targets.keys() - gemini.keys())
    if missing and not allow_partial:
        raise ValueError("Some Gemini requests are still pending")
    assert all(r["requests_sha256"] == lock["requests_sha256"] for r in gemini.values())
    cases = keyed(OUT / "website-cases.jsonl")
    per_case = []
    totals = {"balanced": Counter(), "gemini": Counter()}
    for jid, target in targets.items():
        if jid not in gemini:
            continue
        record = {"judgment_id": jid, "reference_remedy": target["reference_remedy"]}
        for name, table in (("balanced", existing), ("gemini", gemini)):
            result = assess(table[jid]["raw"], cases[jid], target)
            record[name] = result
            count = totals[name]
            count["parser_accepted"] += result["accepted"]
            count["verdict_matches"] += result["verdict_match"]
            count["insufficient_evidence_headlines"] += result["headline"] == "Insufficient evidence"
            count["cases_with_unverified_references"] += bool(result["violations"])
            count["cases_matching_all_targets"] += all(s["matched"] for s in result["targets"])
            for slot in result["targets"]:
                field = slot["field"]
                count[f"{field}_targets"] += 1
                count[f"{field}_matches"] += slot["matched"]
                count[f"{field}_matches_before_guard"] += slot["matched_before_guard"]
                count[f"{field}_targets_visible_in_facts"] += slot["target_terms_visible_in_facts"]
                count[f"{field}_matches_when_visible_in_facts"] += (
                    slot["matched"] and slot["target_terms_visible_in_facts"])
        per_case.append(record)
    comparison = {
        "validation_cases_requested": len(targets), "validation_cases": len(gemini),
        "missing_validation_ids": sorted(missing), "test_cases_used": 0, "model": MODEL,
        "model_versions": sorted({r["model_version"] or MODEL for r in gemini.values()}),
        "gemini_usage": {key: sum(r["usage"].get(key, 0) for r in gemini.values())
                         for key in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")},
        "gemini_median_response_seconds": round(median(r["latency_seconds"] for r in gemini.values()), 3),
        "facts_checked_locally_only_cases": [jid for jid, row in gemini.items()
                                             if row.get("facts_checked_locally_only")],
        "gemini_finish_reasons": dict(Counter(r["finish_reason"] for r in gemini.values())),
        "gemini_verdict_gain_cases": sum(c["gemini"]["verdict_match"] and not c["balanced"]["verdict_match"]
                                        for c in per_case),
        "gemini_verdict_loss_cases": sum(not c["gemini"]["verdict_match"] and c["balanced"]["verdict_match"]
                                         for c in per_case),
        "systems": totals,
    }
    suffix = "-partial" if missing else ""
    (OUT / f"gemini-flash-lite-comparison{suffix}.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf8")
    freeze.dump_rows(OUT / f"gemini-flash-lite-case-scores{suffix}.jsonl", per_case)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    {"generate": generate, "generate-compatible": lambda: generate(relax_facts_schema=True),
     "score": score, "score-partial": lambda: score(allow_partial=True)}[sys.argv[1]]()
