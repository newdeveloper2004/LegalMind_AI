"""Freeze one validation-only inference pack and a separately held scoring pack."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from score import ACTION, TERMS, actions, normalize, read_rows, salient

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"judge-simulation"))
from judge_sim.retrieval.statutes import load_constitution
SPLIT=ROOT/"output/finetune/judgesim"
ARCHIVE=ROOT/"judge-simulation/artifacts"
VALIDATION_RETRIEVAL=ARCHIVE/"quality-audit/validation-statute-retrieval.jsonl"
REVIEWED=ROOT/"scripts/judgesim_reviewed_validation_outcomes.json"
RETRIEVED_INDEX=ARCHIVE/"kaggle-sbert/extracted/index/statutes.jsonl.gz"
CONFIG={"temperature":0,"seed":957,"max_tokens":500,"cache_prompt":False,"response_format":{"type":"json_object"}}

# Scope rules are adjudication aids, bound to an explicit order and a reviewed remedy.
SCOPES = {
 "SCP-2017-0152": [("All connected appeals",r"\b(?:both|all|these|connected)\s+(?:the\s+)?appeals\b|\bthe appeals\b","dismiss")],
 "LHC-2019-5231": [("Constitutional petition and resulting revision remand",None,"remand")],
 "IHC-2021-66228": [
  ("Masood Alam Niazi's petition",r"\b(?:masood alam niazi|both (?:writ )?petitions|all (?:writ )?petitions)\b","dismiss"),
  ("Ziaullah Khan Warsi's petition",r"\b(?:ziaullah khan warsi|both (?:writ )?petitions|all (?:writ )?petitions)\b","dismiss")],
 "SCP-2018-0492": [("All connected petitions for leave",r"\b(?:all|both|these|connected)\s+(?:the\s+)?petitions\b|\bthe petitions\b","dismiss")],
 "SCP-1999-0314": [("Connected appeals",r"\bappeals\b|\bimpugned judgments\b|\bchallenged judgments\b","set_aside")],
 "SCP-2021-1066": [("Respondents' existing pre-arrest bail",None,"cancel_bail")],
 "IHC-2021-25069": [("Respondents' arbitration objections on remand",None,"remand")],
 "LHC-2020-1514": [("Applicant's post-arrest bail",None,"grant_bail")],
 "IHC-2021-30460": [("Applicant's bail",None,"grant_bail")],
 "IHC-2019-0732": [("Respondent 4's appeal before respondent 1",r"\b(?:respondent\s*(?:no\.?\s*)?4|fourth respondent)\b","remand")],
 "LHC-2025-7261": [("Petitioner's representation before a fresh committee",None,"fresh_committee")],
 "IHC-2018-10305": [("Applicant's bail",None,"grant_bail")],
 "IHC-2021-37177": [("All connected petitions",r"\b(?:all|both|these|connected)\s+(?:the\s+)?petitions\b|\bthe petitions\b","dismiss")],
 "IHC-2023-148247": [
  ("Petitioners' request to produce the proceedings record",r"\b(?:petitioner|dw\.?\s*1|record|documents?)","produce_documents"),
  ("Respondent 1's right to cross-examine DW.1",r"\b(?:respondent|cross[- ]examin)","cross_examination")],
 "IHC-2022-98768": [
  ("Naseer's separate drug conviction",r"\bnaseer\b","convict"),
  ("Afaq's separate drug conviction",r"\bafaq\b","convict"),
  ("Noor-ud-din's separate drug conviction",r"\bnoor[ -]ud[ -]din\b","convict")],
 "SCP-2022-0881": [
  ("Criminal appeals remanded to rewrite the judgment",None,"remand"),
  ("Related criminal petitions disposed of as infructuous",r"\bpetitions?\b","moot_disposal")],
 "LHC-2022-9795": [
  ("Respondent 1's departmental appeal returned for decision",None,"remand")],
 "SCP-2019-0551":[("All petitions for leave",r"\b(?:all|both|these|connected)\s+(?:the\s+)?petitions\b|\bthe petitions\b","dismiss")],
 "LHC-2025-8414":[("All constitutional petitions",r"\b(?:all|both|these|connected)\s+(?:the\s+)?(?:constitutional\s+)?petitions\b|\bthe petitions\b","dismiss")],
 "LHC-2023-5972":[("All appeals",r"\b(?:all|both|these|connected)\s+(?:the\s+)?appeals\b|\bthe appeals\b","dismiss")],
 "SCP-2018-0610":[("All petitions for leave",r"\b(?:all|both|these|connected)\s+(?:the\s+)?petitions\b|\bthe petitions\b","dismiss")],
 "LHC-2025-2401":[("Lead and connected writ petitions",r"\b(?:connected|writ|all)\s+(?:writ\s+)?petitions\b","allow")],

}

CORE = {
 "SCP-2017-0152":["dismiss"],"LHC-2019-5231":["remand","set_aside"],"IHC-2021-66228":["dismiss"],
 "SCP-2018-0492":["dismiss"],"SCP-1999-0314":["set_aside"],"SCP-2021-1066":["cancel_bail","set_aside"],
 "IHC-2021-25069":["remand"],"LHC-2020-1514":["grant_bail"],"IHC-2021-30460":["grant_bail"],
 "IHC-2019-0732":["remand","set_aside"],"LHC-2025-7261":["set_aside","fresh_committee","exclude_committee"],
 "IHC-2018-10305":["grant_bail"],"IHC-2021-37177":["dismiss"],"IHC-2023-148247":["set_aside","produce_documents","cross_examination"],
 "IHC-2022-98768":["convict","modification"],"SCP-2022-0881":["set_aside","remand","moot_disposal"],
 "LHC-2022-9795":["set_aside","remand"],"SCP-2019-0551":["dismiss"],"LHC-2025-8414":["dismiss"],
 "LHC-2023-5972":["dismiss"],"SCP-2018-0610":["dismiss"],"LHC-2025-2401":["set_aside"],

}


def dump_rows(path,rows):
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8",newline="\n")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def load_labels():
    labels={}
    with gzip.open(RETRIEVED_INDEX,"rt",encoding="utf-8") as fh:
        for line in fh:
            row=json.loads(line)
            number=row["section_number"]
            match=re.fullmatch(r"O(\w+)-r(\w+)",number.strip(),re.I)
            head=f"Order {match[1]} Rule {match[2]}" if match else f"Section {number.strip()}"
            title=re.sub(r"\s+"," ",row["section_title"]).strip()
            if len(title)>90:
                title=title[:87]+"..."
            labels[row["section_id"]]=f'{head}, {row["act_name"]}'+(f" ({title})" if title else "")
    labels.update({s.section_id:s.label for s in load_constitution(ROOT/"output/constitution/constitution_articles.csv")})
    return labels


def build(out):
    manifest=json.loads((SPLIT/"facts_statutes/manifest.json").read_text(encoding="utf-8"))
    checked={name:hash_file(SPLIT/name) for name in manifest["held_out_sha256"]}
    assert checked==manifest["held_out_sha256"]
    refs={r["judgment_id"]:r for r in read_rows(VALIDATION_RETRIEVAL)}
    val=read_rows(SPLIT/"val_meta.jsonl")
    absent={r["judgment_id"] for r in read_rows(SPLIT/"test_meta.jsonl")}
    training={r["judgment_id"] for r in read_rows(SPLIT/"facts_statutes/train_meta.jsonl")}
    ids={r["judgment_id"] for r in val}
    assert len(ids)==len(val)==273 and len(absent)==284 and len(training)==970
    assert not ids&(absent|training) and not absent&training and ids==refs.keys()
    reviewed=json.loads(REVIEWED.read_text(encoding="utf-8"))
    assert reviewed.keys() <= ids and SCOPES.keys() <= ids
    labels=load_labels()
    core,inputs=[],[]
    system=read_rows(SPLIT/"facts_statutes/train.jsonl")[0]["messages"][0]["content"]
    assert all(e["messages"][0]["content"]==system for e in read_rows(SPLIT/"facts_statutes/train.jsonl"))
    with gzip.open(ROOT/"output/court_judgments/cleaned_judgments.jsonl.gz","rt",encoding="utf-8") as fh:
        docs={r["judgment_id"]:r for line in fh if (r:=json.loads(line))["judgment_id"] in ids}
    assert docs.keys()==ids
    for row,example in zip(val,read_rows(SPLIT/"val.jsonl"),strict=True):
        jid=row["judgment_id"]
        user=example["messages"][1]["content"]
        facts,marker,_=user.removeprefix("CASE FACTS:\n").partition("\n\nPRECEDENTS (retrieved):")
        assert marker and facts.strip()
        packet=refs[jid]
        excerpts="\n\n".join(f"[{i}] {labels[s['id']]}\n{s['excerpt']}" for i,s in enumerate(packet["excerpts"],1))
        prompt=f"CASE FACTS:\n{facts}\n\nSTATUTE EXCERPTS:\n{excerpts}\n\nDecide the case."
        order=docs[jid]["full_text"][-3200:]
        reference=example["messages"][-1]["content"].partition("\n\nRemedy: ")[2]
        if jid in reviewed:
            reference=" ".join(x["remedy"] for x in reviewed[jid]["outcomes"])
        # The automatic screen uses only actions supported by both the final passage and reference.
        anchored=sorted(salient(reference)&actions(order))
        if jid in CORE:
            anchored=CORE[jid]
        if jid not in CORE and len(anchored)>1 and set(anchored)!={"remand","set_aside"}:
            anchored=[]
        inputs.append({"judgment_id":jid,"messages":[{"role":"system","content":system},{"role":"user","content":prompt}],
                       "settings":CONFIG})
        core.append({"judgment_id":jid,"reference_verdict":row["verdict"],"reference_remedy":reference,
                     "order_evidence":order,"source_url":docs[jid]["source_url"],
                     "core_actions":anchored,"scope_provenance":"checked_order" if jid in SCOPES else "not_adjudicated",
                     "remedy_provenance":"checked_order" if jid in CORE else "operative_action_screen" if anchored else "review_required",
                     "prompt_terms":sorted({normalize(term) for term in TERMS.findall(facts)}),
                     "scopes":[{"scope":scope,"scope_regex":pattern,"action":action}
                               for scope,pattern,action in SCOPES.get(jid,())]})
    out.mkdir(parents=True,exist_ok=True)
    dump_rows(out/"validation-inputs.jsonl",inputs)
    dump_rows(out/"validation-gold.jsonl",core)
    with (out/"adjudication-template.csv").open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["judgment_id","reference_verdict","reference_remedy","source_url","remedy_rating",
                         "scoped_outcome_notes","reason"])
        writer.writerows([r["judgment_id"],r["reference_verdict"],r["reference_remedy"],r["source_url"],"","",""] for r in core)
    sha={name:hash_file(out/name) for name in ["validation-inputs.jsonl","validation-gold.jsonl","adjudication-template.csv"]}
    counts={"validation":273,"test_used":0,"cases_with_core_action":sum(bool(r["core_actions"]) for r in core),
            "cases_with_checked_scope":sum(bool(r["scopes"]) for r in core),
            "checked_scope_slots":sum(len(r["scopes"]) for r in core)}
    spec={"counts":counts,"sha256":sha,"held_out_sha256":checked,"generation_settings":CONFIG}
    (out/"evaluation-lock.json").write_text(json.dumps(spec,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(counts))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out-dir",type=Path,required=True)
    build(a.parse_args().out_dir)
