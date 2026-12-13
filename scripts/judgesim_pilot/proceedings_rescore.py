"""Build proceedings annotations and rescore archived predictions without running either pilot."""
import csv
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from score import ACTION, CONTRADICTS, actions, verdict_bucket

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output/finetune/judgesim"
V3 = DATA / "structured_v3"
OUT = DATA / "proceedings_v4"
ART = ROOT / "judge-simulation/artifacts"
RUN = ART / "step957-v3-run"
ABL = ART / "step957-validation-ablation"
WEB = ART / "step957-website-validation"
FORMAL = {"allowed", "partly allowed", "dismissed", "disposed with directions", "acquitted", "convicted"}
REQUEST = r"\b(?:seek\w*|sought|challenge[ds]?|impugn\w*|prays?|prayed|filed|preferre?d|present (?:appeal|petition)|instant (?:appeal|petition))\b"
PRIOR = r"\b(?:had|was|were|previously|earlier|trial court|tribunal|authority|commissioner|magistrate|lower court|high court)\b.{0,140}?\b(?:dismiss\w*|reject\w*|allow\w*|convict\w*|acquit\w*|decreed|upheld|ordered|sentenced|granted)\b"

def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]

def index(path):
    records = rows(path)
    result = {r["judgment_id"]: r for r in records}
    assert len(result) == len(records)
    return result

def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf8")

def clauses(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", text)

def evidence(facts, pattern):
    return [s for s in clauses(facts) if re.search(pattern, s, re.I)]

def context(facts):
    return {"facts": facts, "current_request_evidence": evidence(facts, REQUEST),
            "earlier_decision_evidence": evidence(facts, PRIOR)}

def scope_context(scope, facts, many):
    tokens = re.findall(r"\d+[/-]\d+", scope)
    cues = [re.escape(scope)] + [re.escape(v) for v in tokens]
    passages = evidence(facts, "|".join(cues)) if scope else []
    shared = context(facts)
    return {"current_request": [s for s in passages if re.search(REQUEST,s,re.I)] if many else shared["current_request_evidence"],
            "earlier_decision": [s for s in passages if re.search(PRIOR,s,re.I)] if many else shared["earlier_decision_evidence"]}

def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.lower()))

def visibility(pattern, facts, order):
    if re.search(pattern, facts, re.I):
        return "in_input"
    if re.search(pattern, order, re.I):
        return "order_only"
    return "unresolved"

def direct_citation(ref):
    # Require the instrument to qualify this numbered provision in the evidence.
    # Homonymous numbers and an unrelated instrument elsewhere in a paragraph are insufficient.
    if ref.get("status") != "court_text_support":
        return False
    label = ref["label"].split(" (")[0]
    if ", " not in label:
        return False
    section, act = label.split(", ", 1)
    number = re.search(r"\d+[A-Za-z]?(?:-\w+)?", section)
    if not number:
        return False
    title = normalize(act)
    aliases = [title, re.sub(r" \d{4}$", "", title)]
    for key, forms in {"constitution":["constitution"],"penal code":["ppc","p p c"],
                      "criminal procedure":["crpc","cr p c","cr p c "],
                      "civil procedure":["cpc","c p c"],"control of narcotic":["cnsa"]}.items():
        if key in title:
            aliases += forms
    num = re.escape(normalize(number[0]))
    qualified = r"\b(?:section|article|rule|s|u s)\s+" + num + r"\b(?:\s+[0-9a-z]{1,2}\b){0,2}(?:\s+of)?(?:\s+the)?\s+"
    return any(re.search(qualified + re.escape(a.strip()) + r"\b", normalize(ref["evidence"])) for a in aliases if a)

def training():
    records = index(V3/"case_records.jsonl")
    sims = rows(V3/"simulation_train.jsonl")
    meta = rows(V3/"simulation_meta.jsonl")
    assert len(sims) == len(meta) == 355
    manual = json.loads(Path(__file__).with_name("expanded_simulation_reviews.json").read_bytes())
    csv.field_size_limit(10000000)
    with (ROOT/"output/statutes/all_statutes.csv").open(encoding="utf-8-sig") as f:
        ombudsman = next(r for r in csv.DictReader(f) if r["section_id"]=="EstablishmentoftheOfficeofWafaqiMohtasibOmbudsmanOrder1983-s9")
    result, examples = [], []
    for item, m in zip(sims, meta):
        jid = m["judgment_id"]
        r = records[jid]
        facts, order = r["facts"], r["court_order"]
        old = json.loads(item["messages"][-1]["content"])
        inputs = context(facts)
        targets, pending = [], []
        refs = list(r["law_evidence"])
        for i,ref in enumerate(refs,1):
            assert ref["label"] in item["messages"][1]["content"]
            reviewed = any(sid==ref["id"] for sid,_,_ in manual.get(jid,{}).get("law",[]))
            if reviewed or ref.get("review_status") == "reviewed_expansion" or direct_citation(ref):
                targets.append({"position":i,"id":ref["id"],"source_passage":ref["evidence"]})
            else:
                pending.append(ref["id"])
        if jid == "IHC-2026-274053":
            # Art. 32 describes a prior procedural step. The service exclusion determines jurisdiction.
            quote = next(v["evidence"] for v in refs if "bar on the jurisdiction" in v["evidence"])
            excerpt = re.search(r"\(2\).*?(?=\(3\))",ombudsman["section_text"],re.S)[0].strip()
            refs.append({"id":ombudsman["section_id"],"label":"Article 9(2), Ombudsman Order 1983","excerpt":excerpt})
            targets = [{"position":len(refs),"id":refs[-1]["id"],"source_passage":quote}]
            pending = []
        proceedings = []
        for d in old["dispositions"]:
            formal = verdict_bucket(d["verdict"])
            if d["verdict"] in ("Bail granted","Bail refused"):
                formal = None  # granting bail alone does not establish the formal wording of the order
            if formal not in FORMAL and len(old["dispositions"]) == 1:
                found = {a["verdict"].lower() for a in r["order_target"]["formal_orders"]}
                if len(found) == 1 and found <= FORMAL:
                    formal = next(iter(found))
            proceedings.append({"scope":d["scope"],"formal_verdict":formal if formal in FORMAL else None,
                                "remedy":{k:v for k,v in d.items() if k not in {"scope","verdict"}}})
        inputs["proceeding_context"] = []
        for d in proceedings:
            scope=d["scope"]
            # Withhold order-derived names from the model input.
            if normalize(scope) in normalize(facts):
                inputs["proceeding_context"].append({"scope":scope,**scope_context(scope,facts,len(proceedings)>1)})
        inputs["statutes"] = [{k:v[k] for k in ("id","label","excerpt")} for v in refs]
        target = {"proceedings":proceedings,"applicable_law":[t["position"] for t in targets]}
        result.append({"judgment_id":jid,"input":inputs,"target":target,"citation_evidence":targets,
                       "unresolved_citations":pending,"source_url":r["source_url"]})
        if targets:
            model_inputs = {k:v for k,v in inputs.items() if k != "proceeding_context"}
            # Scope-specific evidence was aligned from the targets and belongs only in the annotation file.
            examples.append({"judgment_id":jid,"messages":[{"role":"system","content":"Decide the current request from the facts and statutes. Return separate proceedings with scope, formal_verdict and remedy. Use null for an unstated formal verdict. Cite applicable numbered statutes."},
                {"role":"user","content":json.dumps(model_inputs,ensure_ascii=False)},{"role":"assistant","content":json.dumps(target,ensure_ascii=False)}]})
    write(OUT/"train/simulation_annotations.jsonl",result)
    write(OUT/"train/simulation_train.jsonl",examples)
    extracted=[]
    for m in rows(V3/"order_extraction_meta.jsonl"):
        r=records[m["judgment_id"]]
        t=r["order_target"]
        details=[]
        for a in t["operative_actions"]:
            details.append({**a,"detail_visibility":{k:visibility(re.escape(a[k]),r["facts"],r["court_order"]) for k in ("recipient","deadline","quote") if a.get(k)}})
        formal=t["formal_orders"]
        linked=[]
        for f in formal:
            joined=[]
            for a in details:
                cue=a.get("scope_evidence") or f["scope"]
                if normalize(f["scope"]) in normalize(cue) and normalize(cue) in normalize(a["quote"]):
                    joined.append(a)
            linked.append({"scope":f["scope"],**scope_context(f["scope"],r["facts"],len(formal)>1),
                           "formal_verdict":f["verdict"],"verdict_evidence":f["quote"],"remedies":joined})
        extracted.append({"proceedings":linked,"judgment_id":m["judgment_id"],"order":r["court_order"],"formal_orders":t["formal_orders"],"operative_actions":details})
    write(OUT/"train/order_annotations.jsonl",extracted)
    return {"training_annotations":len(result),"simulation_examples_with_positive_citations":len(examples),"order_extraction_annotations":len(extracted)}

# Each tuple links a proceeding identifier to its formal outcome and its own relief.
SPECIAL = {
    "IHC-2018-0626":[("appeal",r"\bappeal\b","dismissed","dismiss"),
                     ("connected civil revision","revision",None,"infructuous")],
    "LHC-2019-3161":[("tenant / 176923/2018","tenant|176923","dismissed","dismiss"),
                     ("landlord / 182544/2018","landlord|182544","partly allowed",r"325,?000")],
    "LHC-2015-7942":[("Farooq / appeal 342","farooq|342","dismissed","life imprisonment|imprisonment for life"),
                     ("complainant / appeal 509","mushtaq|anwar|509","dismissed","acquit"),
                     ("murder reference 43","reference|43",None,"not confirmed|negative")],
    "LHC-2024-3436":[("lead appeal","lead|principal|main|objections","allowed","remand"),
                     ("connected FAO 390","390|connected",None,"infructuous")],
    "LHC-2025-0123":[("lead service appeal","lead|main|removal","partly allowed","compulsory retirement"),
                     ("service appeal 19/2010","19|connected",None,"infructuous")],
    "LHC-2022-6969":[("Abdul Aziz","abdul aziz","partly allowed","imprisonment for life|life imprisonment"),
                     ("Muhammad Ahmad","muhammad ahmad","partly allowed","imprisonment for life|life imprisonment"),
                     ("Abdul Rasheed","abdul rasheed","partly allowed","(?:10|ten) years"),
                     ("murder reference","reference",None,"not confirmed|negative")],
}

SCOPE_CUES = {
    "LHC-2019-5231":"revision|constitutional petition",
    "SCP-2021-1066":"respondents?|pre.arrest",
    "IHC-2021-25069":"respondents?|arbitration objection",
    "LHC-2020-1514":"applicant|post.arrest",
    "IHC-2021-30460":"applicant|bail application",
    "LHC-2025-7261":"representation|petitioner",
    "IHC-2018-10305":"applicant|bail application",
    "SCP-2022-0881":"criminal appeals?",
    "LHC-2022-9795":r"departmental appeal|respondent (?:no\.? ?)?1",
}

def expression(pattern):
    return ACTION.get(pattern) or re.compile(pattern,re.I)

def proceeding(scope, name_pattern, formal, remedy):
    return {"scope":scope,"scope_pattern":name_pattern,"formal_verdicts":formal,"remedy_patterns":remedy}

def gold_proceedings(g):
    jid=g["judgment_id"]
    if jid in SPECIAL:
        return [proceeding(s,p,[v] if v else [],[a]) for s,p,v,a in SPECIAL[jid]]
    if g["scopes"]:
        output=[]
        for s in g["scopes"]:
            formal={"allow":"allowed","dismiss":"dismissed"}.get(s["action"])
            if jid=="IHC-2022-98768":
                formal="dismissed"
            output.append(proceeding(s["scope"],s["scope_regex"] or SCOPE_CUES[jid],[formal] if formal else [],[s["action"]]))
        return output
    formal = [v for v in g["accepted_verdicts"] if v in FORMAL]
    if "mixed outcomes" in g["accepted_verdicts"]:
        formal=[]  # no blanket verdict without supported party attribution
    remedy=list(g["core_actions"])
    if jid=="IHC-2024-185843":
        remedy=["dismiss"]
    if jid=="IHC-2022-75658":
        remedy=[]
    if g["label_reviewed"]:
        reviewed=[p for _,p in g["reviewed_slots"] if p in ACTION]
        if reviewed:
            remedy=reviewed
    return [proceeding("Current request",None,formal,remedy)]

def detail_text(d,field):
    if field in {"change","preserved"}:
        return " ".join(str(c.get(field,"")) for c in d["order_changes"])
    return d.get(field,"")

def main():
    lock=json.loads((RUN/"v3-evaluation-lock.json").read_bytes())
    for filename,digest in lock["held_out_sha256"].items():
        assert sha256((DATA/filename).read_bytes()).hexdigest()==digest
    gold=index(ABL/"validation-gold-reviewed.jsonl")
    cases=index(WEB/"website-cases.jsonl")
    detail=index(WEB/"website-remedy-targets.jsonl")
    statute_review=json.loads(Path(__file__).with_name("validation_statute_reviews.json").read_bytes())
    training_ids=index(V3/"training_catalog.jsonl").keys()
    assert gold.keys()==cases.keys()==detail.keys()==index(DATA/"val_meta.jsonl").keys()
    test_ids=index(DATA/"test_meta.jsonl").keys()
    assert len(gold)==273 and len(test_ids)==284 and not (gold.keys() & test_ids or training_ids & (test_ids | gold.keys()))
    summary=training()
    provenance=json.loads((ABL/"input-provenance.json").read_bytes())
    refs={}
    for jid,g in gold.items():
        facts=cases[jid]["case"]["facts"]
        order=g["order_evidence"]
        proceedings=gold_proceedings(g)
        for p in proceedings:
            pat=p["scope_pattern"]
            passages=evidence(facts,pat) if pat else []
            p["input_scope_evidence"]=passages
            p.update(scope_context(p["scope"],facts,len(proceedings)>1))
            if len(proceedings)>1:
                p["current_request"]=[s for s in passages if re.search(REQUEST,s,re.I)]
                p["earlier_decision"]=[s for s in passages if re.search(PRIOR,s,re.I)]
        slots=[{"field":f,"name":n,"pattern":p,"visibility":visibility(p,facts,order)} for f,n,p in detail[jid]["targets"]]
        # Named provision review is independent of both archived predictions.
        statute_ids={sid for sid,_ in statute_review.get(jid,[])}
        packet=cases[jid]["statutes"]
        offered={i:r["section_id"] for i,r in enumerate(packet,1) if r["section_id"] in statute_ids}
        # Require literal local instrument/section evidence for additional unreviewed opinion hits.
        support={}
        candidates={v["id"] for v in provenance[jid]["source_guided_statutes"]}
        for i,r in enumerate(packet,1):
            if r["section_id"] not in candidates or i in offered:
                continue
            for sentence in clauses(order):
                if len(sentence)>1200 or re.search(r"counsel|contend|argued|submitted",sentence,re.I):
                    continue
                if direct_citation({"label":r["label"],"status":"court_text_support","evidence":sentence}):
                    support[i]=sentence
                    break
        refs[jid]={"order_citation_evidence":support,"judgment_id":jid,"input":context(facts),"proceedings":proceedings,
                   "reference_remedy":g["reviewed_remedy"],"order_evidence":order,"source_url":g["source_url"],
                   "details":slots,"reviewed_statute_ids":sorted(statute_ids),"reviewed_positions":offered,
                   "reviewed_remedy_details":[{"name":n,"pattern":p,"visibility":visibility(expression(p).pattern,facts,order)} for n,p in g["reviewed_slots"]]}
    write(OUT/"validation/references.jsonl",refs.values())
    for model in ("balanced","structured-v3"):
        data=[r for r in rows(RUN/f"{model}-case-scores.jsonl") if r["task"]=="simulation"]
        assert len(data)==273 and {r["judgment_id"] for r in data}==refs.keys()
        counts=Counter()
        output=[]
        for row in data:
            jid=row["judgment_id"]
            ref=refs[jid]
            score=row["score"]
            ds=score["dispositions"]
            breakdown=[]
            for p in ref["proceedings"]:
                pattern=p["scope_pattern"]
                eligible=[d for d in ds if (pattern and re.search(pattern,d["scope"],re.I)) or (not pattern and len(ref["proceedings"])==1)]
                formal=p["formal_verdicts"]
                remedies=p["remedy_patterns"]
                vm=any(verdict_bucket(d["verdict"]) in formal for d in eligible) if formal else None
                rm=any(all(expression(a).search(d["remedy"]) and not (CONTRADICTS.get(a,set()) & actions(d["remedy"])) for a in remedies) for d in eligible) if remedies else None
                if p["scope"] != "Current request" and pattern:
                    counts["scoped_proceedings"]+=1
                    counts["scoped_action_matches"]+=bool(rm)
                breakdown.append({"scope":p["scope"],"verdict_match":vm,"remedy_match":rm})
                for name,match in [("formal",vm),("remedy",rm)]:
                    if match is not None:
                        counts[name+"_total"]+=1
                        counts[name+"_matched"]+=match
            details=[]
            for slot in ref["details"]:
                hit=any(re.search(slot["pattern"],detail_text(d,slot["field"]),re.I) for d in ds)
                key=slot["visibility"]
                counts[key+"_total"]+=1
                counts[key+"_matched"]+=hit
                details.append({"field":slot["field"],"visibility":key,"match":hit})
            offered=set(ref["reviewed_positions"])
            selected=set(score["applicable_law"])
            cited=offered|set(ref["order_citation_evidence"])
            counts["citation_evidence_cases"]+=bool(cited)
            counts["citation_evidence_offered"]+=len(cited)
            counts["citation_evidence_selected"]+=len(cited & selected)
            if offered:
                counts["citation_covered_cases"]+=1
                counts["reviewed_positions_offered"]+=len(offered)
                counts["reviewed_positions_selected"]+=len(offered & selected)
                counts["other_positions_selected_on_covered_cases"]+=len(selected-offered)
            counts["cases"]+=1
            counts["legacy_verdict_matches"]+=score["verdict_match"]
            output.append({"judgment_id":jid,"proceedings":breakdown,"details":details,"selected_reviewed_positions":sorted(selected&offered)})
        write(OUT/f"validation/{model}-scores.jsonl",output)
        summary[model]=dict(counts)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
