"""Score saved inference identically with the archived and request-first protocols."""
import json
from collections import Counter
from hashlib import sha256
import re
import sys
from zipfile import ZipFile

from proceedings_rescore import ART, DATA, OUT, WEB, expression, index
from scope_names import FILE, alias_group, claimant_part
from score import CONTRADICTS, actions

sys.path.insert(0, str(ART.parent))
from judge_sim.agents.dispositions import check_operative_details
from judge_sim.schemas import Disposition

DEST = ART / "step957-scope-run"

def score_model(rows, refs, cases, aliases):
    topics = json.loads((DEST/"validation-request-topics.json").read_bytes())
    counts = Counter()
    cases_out = []
    for item in rows:
        jid = item["judgment_id"]
        ref = refs[jid]
        facts = cases[jid]["case"]["facts"]
        raw = json.loads(item["raw"])
        decisions = [check_operative_details(Disposition.model_validate(d),facts)
                     for d in raw.get("dispositions", [])]
        counts['role_abstentions'] += not decisions and item['finish_reason'] == 'stop'
        valid = bool(decisions) and item["finish_reason"] == "stop"
        counts["valid_cases"] += valid
        counts["cases"] += 1
        counts["decisions"] += len(decisions)
        counts["multi_disposition_cases"] += len(decisions)>1
        counts["cases_with_request_text"] += bool(decisions) and all(d.current_request.strip() for d in decisions)
        topic_results = []
        for probe in topics.get(jid, []):
            subjects = [d for d in decisions if re.search(probe["scope_pattern"],claimant_part(d.scope),re.I)]
            topic_hit = any(re.search(probe["request_topic_pattern"],d.current_request,re.I) for d in subjects)
            counts["input_scope_probes"] += 1
            counts["input_scope_hits"] += bool(subjects)
            counts["input_scope_and_topic_hits"] += topic_hit
            topic_results.append({**probe,"scope_match":bool(subjects),"request_topic_match":topic_hit})
        assessments=[]
        for target in ref["proceedings"]:
            pattern = target["scope_pattern"]
            groups = []
            if pattern:
                groups = alias_group(decisions, aliases.get(jid, {}).get(target['scope']))
                eligible = [d for d in decisions if re.search(pattern,claimant_part(d.scope),re.I)]
                counts["additional_name_matches"] += bool(groups and not eligible)
                counts["scope_targets"] += 1
                counts["matched_scopes"] += bool(eligible or groups)
            else:
                eligible = decisions
            def remedy_ok(d):
                return all(expression(a).search(d.remedy) and not (CONTRADICTS.get(a,set()) & actions(d.remedy))
                           for a in target["remedy_patterns"])
            rm = None
            if target["remedy_patterns"]:
                rm = any(remedy_ok(d) for d in eligible) or (
                    bool(groups) and all(any(remedy_ok(d) for d in member) for member in groups))
                counts["remedy_targets"] += 1
                counts["linked_remedies"] += rm
                counts["remedy_action_any_scope"] += any(remedy_ok(d) for d in decisions)
                if pattern:
                    counts["linked_scoped_remedies"] += rm
            assessments.append({"scope":target["scope"],"scope_match":bool(eligible or groups) if pattern else None,
                                "name_match":bool(groups), "linked_remedy":rm})
        cases_out.append({"judgment_id":jid,"valid":valid,"targets":assessments,"input_scope_and_topic":topic_results,
                          "decisions":[d.model_dump(mode="json") for d in decisions]})
    return counts,cases_out

def main():
    refs = index(OUT/"validation/references.jsonl")
    cases = index(WEB/"website-cases.jsonl")
    assert len(refs)==273 and refs.keys()==cases.keys()==index(DATA/"val_meta.jsonl").keys()
    test_ids = index(DATA/'test_meta.jsonl').keys()
    assert len(test_ids) == 284 and not test_ids & refs.keys()
    result={}
    aliases = json.loads(FILE.read_bytes())
    for jid, records in aliases.items():
        assert records.keys() <= {t['scope'] for t in refs[jid]['proceedings']}
        assert all(r['source_evidence'] and r['source_url'] for r in records.values())
    original = DEST/'scope-v1-paired-predictions.zip'
    for protocol,archive in [('baseline', original), ('strict', DEST/'scope-role-v2-paired-predictions.zip'),
                             ('role-checked', DEST/'scope-role-v3-paired-predictions.zip')]:
        with ZipFile(archive) as z:
            for name in ("balanced","structured-v3"):
                rows = list(map(json.loads, z.open(name + '.jsonl')))
                assert all(r['task'] == 'scope_simulation' for r in rows)
                assert all(r['finish_reason'] == 'stop' for r in rows)
                for row in rows:
                    raw = json.loads(row['raw'])
                    assert bool(raw['dispositions']) != bool(raw.get('role_abstention'))
                assert len(rows)==273 and {r["judgment_id"] for r in rows}==refs.keys()
                with ZipFile(DEST/"inference.zip") as pack:
                    lock=json.loads(pack.read("inference-lock.json"))
                    assert sha256(pack.read("v3-validation-requests.jsonl")).hexdigest()==lock["requests_sha256"]
                    assert all(r["requests_sha256"]==lock["requests_sha256"] for r in rows)
                metrics, detail=score_model(rows,refs,cases,aliases)
                result[f"{protocol}/{name}"]=metrics
                (DEST/f"{protocol}-{name}-scores.jsonl").write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in detail),encoding="utf8")
    (DEST/"role-comparison.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
