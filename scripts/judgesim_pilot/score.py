"""Locked JudgeSim verdict, remedy and scoped-outcome scoring."""
import argparse
from hashlib import sha256
from collections import Counter
import json
from pathlib import Path
import re

PATTERNS = {
    "grant_bail":r"\b(?:grant(?:s|ed)?|allow(?:s|ed)?|admit(?:s|ted)? (?:[^.]{0,24} )?to|releas(?:e|es|ed) (?:[^.]{0,36} )?on|confirm(?:s|ed)?)\b[^.;]{0,65}\bbail\b|\bbail\b[^.;]{0,40}\b(?:granted|allowed|confirmed)\b",
    "refuse_bail":r"\b(?:refus\w*|declin\w*|den\w*|dismiss\w*)\b[^.;]{0,60}\bbail\b|\bbail\b[^.;]{0,58}\b(?:refused|declined|denied|dismissed)\b",
    "cancel_bail":r"\b(?:cancel\w*|recall\w*|revok\w*)\b[^.;]{0,55}\bbail\b|\bbail\b[^.;]{0,110}\b(?:is|was|hereby)\s+(?:hereby\s+)?(?:cancelled|canceled|recalled|revoked)\b",
    "dismiss":r"\bdismiss(?:ed|es)?\b|\b(?:leave|relief)\s+(?:is\s+)?(?:refused|declined|denied)\b|\bno relief (?:is |was )?granted\b",
    "allow":r"\b(?:allow(?:s|ed)?|accept(?:s|ed)?)\b",
    "set_aside":r"\b(?:set[ -]aside|quash\w*|annul\w*|vacat\w*)\b",
    "remand":r"\b(?:remand\w*|remit(?:s|ted)?|return\w*\s+(?:the\s+)?(?:matter|case|appeal|petition|proceedings?)|"
             r"sent back|decid\w*\s+afresh|fresh (?:hearing|decision|adjudication)|redetermination)\b",
    "acquit":r"\bacquit(?:s|ted|tal)?\b",
    "convict":r"\bconvict(?:s|ed|ion)?\b",
    "reinstatement":r"\breinstat\w*\b",
    "damages":r"\b(?:awards?|grant\w*|pays?|payable)\b[^.;]{0,50}\b(?:damages|compensation)\b",
    "modification":r"\b(?:modif\w*|reduc\w*|enhanc\w*|commut\w*)\b",
    "produce_documents":r"\b(?:permit\w*|allow\w*|right to)\b[^.;]{0,110}\bproduc\w*\b[^.;]{0,85}\b(?:record|documents?|evidence)\b",
    "cross_examination":r"\b(?:permit\w*|allow\w*|right to|may)\b[^.;]{0,100}\bcross[- ]examin\w*\b",
    "moot_disposal":r"\b(?:infructuous|moot)\b",
    "fresh_committee":r"\b(?:new|fresh|reconstituted) committee\b",
    "exclude_committee":r"\b(?:exclud\w*|without)\b[^.;]{0,95}\b(?:original|prior|earlier|decided|previous|involved)\b",
}
ACTION = {name:re.compile(rx,re.I) for name,rx in PATTERNS.items()}
VERDICT_ALIASES={
 "appeal allowed":"allowed","petition accepted":"allowed","revision allowed":"allowed",
 "reference allowed":"allowed","appeal dismissed":"dismissed","petition dismissed":"dismissed",
 "revision dismissed":"dismissed","appeal partly allowed":"partly allowed","petition partly allowed":"partly allowed",
 "revision partly allowed":"partly allowed","case remanded":"remanded","mixed appeal outcomes":"mixed outcomes",
 "bail granted":"allowed","bail refused":"dismissed","bail canceled":"bail cancelled",
}
CONTRADICTS={
 "dismiss":{"reinstatement","grant_bail","remand"}, "grant_bail":{"refuse_bail","cancel_bail"},
 "refuse_bail":{"grant_bail"},"cancel_bail":{"grant_bail"}, "remand":{"reinstatement"},
 "acquit":{"convict"},
}
TERMS=re.compile(r"(?i)\b(?:rs\.?\s*|rupees\s+|pkr\s*)\d[\d,]*(?:\.\d+)?"
                 r"|\b(?:within\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?|years?|surety|sureties)\b")
WITHDRAWAL=re.compile(r"(?i)\b(?:not pressed|withdrawn|infructuous|reserved judgment|leave to appeal is granted)\b")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.casefold().replace(",","")))


def verdict_bucket(text):
    label=" ".join(text.casefold().strip(" .:-").split())
    return VERDICT_ALIASES.get(label,label)


def actions(text):
    return {name for name,rx in ACTION.items() if rx.search(text)}


def salient(text):
    a=actions(text)
    if a & {"grant_bail","refuse_bail","cancel_bail"}:
        return a & {"grant_bail","refuse_bail","cancel_bail"}
    if "remand" in a:
        return a & {"remand","set_aside"}
    if "acquit" in a:
        return {"acquit"}
    if "modification" in a and a & {"set_aside","convict","damages"}:
        return a & {"modification","set_aside","convict","damages"}
    if "set_aside" in a:
        return {"set_aside"}
    if "dismiss" in a and not (a & {"reinstatement","allow"}):
        return {"dismiss"}
    return a & {"reinstatement","damages","fresh_committee","modification"}


def assessment(row, prediction):
    seen=actions(prediction["remedy"])
    unsupported=[term for term in TERMS.findall(prediction["remedy"])
                 if normalize(term) not in row["prompt_terms"]]
    required=set(row["core_actions"])
    rule_conflict=any(CONTRADICTS.get(item,set()) & seen for item in required)
    if required:
        n=len(required&seen)
        automatic="miss" if rule_conflict or not n else ("match" if n==len(required) else "partial")
    else:
        automatic="unscored"
    scopes=[]
    parts=re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n|;",prediction["remedy"])
    for scope in row["scopes"]:
        hit=False
        for part in parts:
            if scope["scope_regex"] and not re.search(scope["scope_regex"],part,re.I):
                continue
            actual=actions(part)
            if scope["action"] in actual and not (CONTRADICTS.get(scope["action"],set())&actual):
                hit=True
        scopes.append({"scope":scope["scope"],"matched":hit})
    return {"judgment_id":row["judgment_id"],"verdict_match":verdict_bucket(prediction["verdict"])==verdict_bucket(row["reference_verdict"]),
            "remedy_core_screen":automatic,"unsupported_specific_terms_screen":unsupported,"scoped_outcomes_screen":scopes}


def score(gold_path,prediction_path,out_path,lock_path,*,historical=False):
    lock=json.loads(lock_path.read_text(encoding="utf-8"))
    if sha256(gold_path.read_bytes()).hexdigest()!=lock["sha256"]["validation-gold.jsonl"]:
        raise ValueError("Gold file differs from the locked validation references")
    gold={r["judgment_id"]:r for r in read_rows(gold_path)}
    predictions={}
    failures=Counter()
    for row in read_rows(prediction_path):
        jid=row["judgment_id"]
        if jid in predictions:
            raise ValueError(f"Duplicate prediction for {jid}")
        if not historical and row.get("validation_inputs_sha256")!=lock["sha256"]["validation-inputs.jsonl"]:
            raise ValueError(f"Prediction for {jid} came from different inputs")
        failures["request_errors"]+=bool(row.get("request_error"))
        failures["invalid_outputs"]+=bool(row.get("invalid_output"))
        ruling=row.get("ruling",row)
        predictions[jid]={"verdict":ruling.get("verdict",""),"remedy":ruling.get("remedy","")}
    if len(gold)!=273 or predictions.keys()!=gold.keys():
        raise ValueError("Predictions must cover the locked 273 validation IDs exactly")
    records=[assessment(row,predictions[jid]) for jid,row in gold.items()]
    counts=Counter(r["remedy_core_screen"] for r in records)
    scoped_cases=[r for r in records if r["scoped_outcomes_screen"]]
    slots=[s for r in scoped_cases for s in r["scoped_outcomes_screen"]]
    summary={"validation_cases":len(records),"historical_prompt":historical,**failures,"headline_verdict_matches":sum(r["verdict_match"] for r in records),
             "remedy_screen":dict(counts),"cases_flagged_for_unsupplied_terms":sum(bool(r["unsupported_specific_terms_screen"]) for r in records),
             "scoped_cases":len(scoped_cases),"scoped_outcomes_matched":sum(s["matched"] for s in slots),
             "scoped_outcomes_total":len(slots),"scoped_cases_all_outcomes_matched":sum(all(s["matched"] for s in r["scoped_outcomes_screen"]) for r in scoped_cases)}
    out_path.mkdir(parents=True,exist_ok=True)
    (out_path/"scores.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    (out_path/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--lock",type=Path,required=True)
    parser.add_argument("--historical",action="store_true",help="Score archived outputs separately from the locked pilot comparison")
    args=parser.parse_args()
    score(args.gold,args.predictions,args.output,args.lock,historical=args.historical)
