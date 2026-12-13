"""Build a train-only JudgeSim dataset with source-backed outcome targets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "judge-simulation"))

from judge_sim.retrieval.legal_references import LegalReferenceLookup
from judge_sim.retrieval.statute_excerpts import subsection_excerpt
from judge_sim.retrieval.statutes import load_constitution
from judge_sim.schemas import StatuteSection
from judgesim_order_recovery import BAIL_REQUEST, PLURAL, recover

DATA = ROOT / "output/finetune/judgesim"
DEST = DATA / "facts_statutes"
REVIEWS = ROOT / "scripts/judgesim_reviewed_training_outcomes.json"
VERIFIED = ROOT / "scripts/judgesim_facts_statutes_verified.json"
SYSTEM = (
    "You are LegalMind's judge simulator for Pakistani courts. Decide the current request from the "
    "case facts and supplied statute excerpts. Return JSON with applicable_law (source numbers), "
    "verdict and remedy. State the operative action for each distinguishable party, claim or appeal. "
    "Use Partly allowed only when part of the same request succeeds and another part fails. "
    "Use Mixed outcomes for different results on separate requests. State any supported bail "
    "conditions, remand forum or deadline. Leave unspecified terms open."
)
KEYS = {"Allowed","Dismissed","Partly allowed","Remanded","Bail granted","Bail refused",
        "Bail cancelled","Acquitted","Convicted","Order modified","Disposed with directions","Mixed outcomes"}
LABELS = {
    "Appeal Allowed":"Allowed", "Petition Accepted":"Allowed", "Revision Allowed":"Allowed",
    "Reference Allowed":"Allowed", "Appeal Dismissed":"Dismissed", "Petition Dismissed":"Dismissed",
    "Revision Dismissed":"Dismissed", "Appeal Partly Allowed":"Partly allowed",
    "Petition Partly Allowed":"Partly allowed", "Revision Partly Allowed":"Partly allowed",
    "Case Remanded":"Remanded", "Order Modified":"Order modified",
    "Disposed With Directions":"Disposed with directions", "Mixed Appeal Outcomes":"Mixed outcomes",
    "Acquitted":"Acquitted", "Convicted":"Convicted", "Bail Cancelled":"Bail cancelled",
    "Bail Granted":"Bail granted", "Bail Refused":"Bail refused",
}
REQUEST = r"(?:appeals?|petitions?|revisions?|references?|applications?|suits?)"
OPERATIVE = re.compile(
    rf"\b(?:we\s+(?:accordingly\s+|therefore\s+)?(?:allow|accept|dismiss|partly allow|dispose of)\s+(?:(?:these|the|both|all|this|instant|present|above|captioned|connected)\s+){{0,3}}{REQUEST}|"
    rf"(?:(?:instant|present|captioned|above|connected|both|these|this)\s+)?{REQUEST}\s+(?:is|are|stands?|shall stand)\s+(?:hereby\s+|accordingly\s+|therefore\s+)*(?:partl(?:y|ially)\s+allowed|allowed\s+in\s+part|allowed|accepted|dismissed|disposed\s+of)|"
    r"(?:we\s+)?(?:hereby\s+)?(?:remand|remit)\s+(?:the|this)\s+(?:matter|case|appeals?|petitions?)|"
    r"(?:matter|case|appeal|petition)\s+(?:is|are)\s+(?:hereby\s+)?(?:remanded|remitted)|"
    r"(?:is|are)\s+(?:hereby\s+)?(?:admitted|enlarged|released)\s+(?:to|on)\s+(?:(?:pre|post)[ -]arrest\s+)?bail|"
    r"(?:pre[ -]arrest\s+|post[ -]arrest\s+)?bail\s+(?:is|are|already granted[\w ,]{0,40}is)\s+(?:hereby\s+)?(?:granted|refused|cancelled|canceled|dismissed)|"
    r"(?:is|are)\s+(?:hereby\s+)?(?:acquitted|convicted)\b)", re.I
)
BAIL = re.compile(r"\bbail\b",re.I)
SOURCE_CUES = re.compile(
    r"(?i)\b(?:for (?:what has been discussed|the (?:foregoing|above) reasons)|"
    r"in view of (?:the )?(?:above|foregoing)|for the reasons (?:stated|recorded|discussed) above|"
    r"consequently|accordingly|as a result)\b"
)
FOOTER = re.compile(r"(?im)^\s*(?:\([^\n]{1,85}\)\s*\n+\s*(?:chief justice|judges?)\b|"
                    r"(?:chief justice|judge|judges)\s*$|announced in (?:open )?court\b|approved for reporting\b)")
BOILERPLATE = re.compile(r"(?i)\b(?:impugned|challenged|under challenge|under appeal)\b")
REMAND = re.compile(r"(?i)\b(?:remand(?:ed)?|remit(?:ted)?|decid(?:ed|e) afresh|fresh hearing|re-trial|retrial)\b")
SET_ASIDE = re.compile(r"(?i)\b(?:set[ -]aside|quash(?:ed)?)\b")
CONTRARY = re.compile(r"(?i)\b(?:not (?:hereby )?(?:allowed|dismissed|granted|remanded)|quoted as under)\b")
UNSAFE_SCOPE = re.compile(r"(?i)\b(?:partly|in part|partially|in so far as|subject to modification)\b")
OTHER_DIRECTIONS = re.compile(
    r"(?i)\b(?:direct(?:s|ed|ion|ions)?|restrain(?:ed)?|"
    r"restore(?:s|d)?|reinstate(?:s|d)?|compensation|sentenc(?:e|ed)|forfeit(?:ed)?|"
    r"back benefits|costs (?:of|are|shall)|set[ -]aside|remand(?:ed)?|remit(?:ted)?)\b"
)
ALIASES = {r"\bCr\.?\s*P\.?\s*C\b\.?":"CrPC", r"\bC\.\s*P\.\s*C\b\.?":"CPC",
           r"\bP\.\s*P\.\s*C\b\.?":"PPC"}
SUPPORT = {
    "Allowed": ("allow", "accept"), "Dismissed": ("dismiss", "reject", "refus"),
    "Partly allowed": ("partly", "partially", "in part"),
    "Remanded": ("remand","remit","afresh","fresh decision"), "Acquitted": ("acquit",),
    "Convicted": ("convict",), "Order modified": ("modif","reduc","enhanc"),
    "Bail granted": ("bail",), "Bail refused": ("bail",), "Bail cancelled": ("bail",),
    "Disposed with directions": ("direct","disposed"), "Mixed outcomes": ("dismiss","allow","accept"),
}


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.casefold()))


def law_aliases(text):
    for expression, name in ALIASES.items():
        text = re.sub(expression, name, text, flags=re.I)
    return text


def lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def file_hash(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def facts_from(row):
    messages = row["messages"]
    assert [m["role"] for m in messages] == ["system","user","assistant"]
    facts, marker, _ = messages[1]["content"].partition("\n\nPRECEDENTS (retrieved):")
    assert marker and facts.startswith("CASE FACTS:\n")
    return facts.removeprefix("CASE FACTS:\n").strip()


def split(name, size):
    metadata = lines(DATA / f"{name}_meta.jsonl")
    examples = lines(DATA / f"{name}.jsonl")
    pairs = {m["judgment_id"]:(m, facts_from(e)) for m,e in zip(metadata,examples,strict=True)}
    if len(pairs) != size:
        raise ValueError(f"{name} has {len(pairs)} distinct judgments, expected {size}")
    return pairs


def document_key(doc):
    url = urlsplit(doc["source_url"])
    return (url.netloc.casefold(), unquote(url.path).casefold().rstrip("/"), unquote(url.fragment).casefold())


def provisions():
    csv.field_size_limit(10_000_000)
    with (ROOT / "output/statutes/all_statutes.csv").open(encoding="utf-8-sig",newline="") as handle:
        sections = [
            StatuteSection(section_id=r["section_id"],act_name=r["act_name"],section_number=r["section_number"],
                           section_title=r["section_title"],text=r["section_text"],
                           legal_area=r["legal_area"],source_url=r["source_url"])
            for r in csv.DictReader(handle) if r["section_text"].strip()
        ]
    sections.extend(load_constitution(str(ROOT / "output/constitution/constitution_articles.csv")))
    return LegalReferenceLookup(sections), {section.section_id:section for section in sections}


def final_passage(doc):
    tail = doc["full_text"][-4800:]
    # A signature or reporting footer closes, rather than forms part of, the operative order.
    footer = FOOTER.search(tail, max(0,len(tail)-1100))
    return tail[:footer.start()].rstrip() if footer else tail.rstrip()


def source_actions(passage):
    tags = set()
    for found in OPERATIVE.finditer(passage):
        p=found[0].casefold()
        if BAIL.search(p):
            tag = "Bail cancelled" if re.search(r"cancell?ed",p) else (
                "Bail refused" if re.search(r"refused|dismissed",p) else "Bail granted")
        elif re.search(r"\b(?:partl(?:y|ially)|in part)\b",p):
            tag = "Partly allowed"
        elif "remand" in p or "remit" in p:
            tag = "Remanded"
        elif "acquitted" in p:
            tag = "Acquitted"
        elif "convicted" in p:
            tag = "Convicted"
        elif re.search(r"\bdismiss",p):
            tag = "Dismissed"
        elif re.search(r"\bdispos",p):
            tag = "Disposed with directions"
        else:
            tag = "Allowed"
        tags.add(tag)
    return tags


def candidate_order(doc):
    passage = final_passage(doc)
    # A short operative passage near the end, with later directions included.
    matches = list(OPERATIVE.finditer(passage))
    if not matches or len(passage)-matches[-1].end()>780:
        return ""
    triggers = [m for m in SOURCE_CUES.finditer(passage) if 0 <= matches[-1].start()-m.start() <= 550]
    start = triggers[-1].start() if triggers else max(passage.rfind(". ",0,matches[-1].start())+2,
                        passage.rfind("\n",0,matches[-1].start())+1)
    candidate = passage[start:].strip()
    return candidate if len(candidate)<=1200 and not CONTRARY.search(candidate) else ""


def training_excerpt(text, facts, preferred):
    if preferred and all(re.fullmatch(r"[a-z]", label) for label in preferred):
        # Definition sections use top-level letters. Keep the requested clause
        # and its continuations together, including any embedded proviso.
        markers=list(re.finditer(r"(?m)^[ \t]*\(([a-z])\)[ \t]+",text))
        if markers and all(a[1] < b[1] for a,b in zip(markers,markers[1:])):
            ends=[m.start() for m in markers[1:]]+[len(text)]
            clauses={m[1]:text[m.start():end].strip() for m,end in zip(markers,ends,strict=True)}
            if set(preferred)<=clauses.keys():
                selected=[text[:markers[0].start()].strip(),*(clauses[k] for k in sorted(preferred))]
                excerpt="\n[...]\n".join(filter(None,selected))
                if len(excerpt.split())<=550:
                    return excerpt
    return subsection_excerpt(text,facts,tuple(sorted(preferred)),550)


def resolve_law(lookup, meta, facts, doc, operative, *, bail_decision=None):
    section_hits = {}
    # Require corroboration in the judgment. The earlier generated annotation is a candidate index.
    found = lookup.find(law_aliases(doc["full_text"]),doc["legal_area"])
    confirmed = {x.section.section_id for x in found}
    def add(mentions):
        for x in mentions:
            sid = x.section.section_id
            if sid in confirmed:
                section, requested = section_hits.setdefault(sid,(x.section,set()))
                requested.update(x.subsections)
    focus_before = doc["full_text"].rpartition(operative)[0][-4200:]
    add(lookup.find(law_aliases(facts),doc["legal_area"]))
    for name in meta["applicable_law"]:
        add(lookup.find(law_aliases(name),doc["legal_area"]))
    # Use directly cited law near the operative paragraph only to recover missing references.
    if not section_hits:
        add(lookup.find(law_aliases(focus_before+"\n\n"+operative),doc["legal_area"]))
    # Bail requires the procedural authority, even when the prior summary listed only the charge.
    requires_bail = bool(re.search(r"(?i)\b(?:bail|surety|sureties)\b",operative)) if bail_decision is None else bail_decision
    if requires_bail:
        bail = [x for x in found if x.section.section_id in {
            "CodeofCriminalProcedure1898-s497","CodeofCriminalProcedure1898-s498"}]
        if not bail:
            return []
        existing = dict(section_hits)
        section_hits.clear()
        add(bail)
        for key,value in existing.items():
            section_hits.setdefault(key,value)
    result=[]
    for section, preferred in section_hits.values():
        excerpt=training_excerpt(section.text,facts,preferred)
        if excerpt:
            result.append({"id":section.section_id,"label":section.label,"excerpt":excerpt,
                           "subsections":sorted(preferred),"source_url":section.source_url})
        if len(result)==3:
            break
    if requires_bail and not any(s["id"] in {
        "CodeofCriminalProcedure1898-s497","CodeofCriminalProcedure1898-s498"} for s in result):
        return []
    return result


def order_scope(facts, reviewed_scope):
    # Keep case-level scope names only if the case input identifies them.
    scope = reviewed_scope.split(", petition ")[0]
    return scope if f" {normalized(scope)} " in f" {normalized(facts)} " else ""


def safe_remedy(tag, evidence, facts):
    remand = bool(REMAND.search(evidence))
    prefix = "Set aside the challenged decision and " if SET_ASIDE.search(evidence) and remand else ""
    if remand:
        return prefix + "return the matter for a fresh decision." if prefix else "Return the matter for a fresh decision."
    if tag == "Bail granted":
        return "Grant bail."
    if tag == "Bail refused":
        return "Refuse bail."
    if tag == "Bail cancelled":
        return "Cancel bail."
    if tag == "Acquitted":
        return "Acquit the accused."
    if tag == "Dismissed":
        return "Dismiss the request."
    if tag == "Allowed" and SET_ASIDE.search(evidence) and BOILERPLATE.search(evidence):
        return "Allow the request and set aside the challenged decision."
    return ""


def annotated_target(review, source, facts):
    base=LABELS.get(review["verdict"])
    if not base:
        return None
    tail=source.casefold()
    if not any(cue in tail for cue in SUPPORT[base]) or not OPERATIVE.search(source):
        return None
    lead_tags=source_actions(source)
    outcomes=review["outcomes"]
    if len(outcomes)==1:
        evidence=outcomes[0]["remedy"]
        if BAIL.search(evidence) and BAIL.search(facts):
            if re.search(r"(?i)\bcancel\b",evidence) and "Bail cancelled" in lead_tags:
                base="Bail cancelled"
            elif re.search(r"(?i)\b(?:grant|release)\b",evidence) and "Bail granted" in lead_tags:
                base="Bail granted"
            elif base=="Dismissed" and ("Bail refused" in lead_tags or "Dismissed" in lead_tags):
                base="Bail refused"
        if "Acquitted" in lead_tags and re.search(r"(?i)\bacquit",evidence):
            base="Acquitted"
        remedy=safe_remedy(base,evidence,facts)
        if not remedy:
            return None
        return base,remedy
    scoped=[]
    for item in outcomes:
        scope=order_scope(facts,item["scope"])
        evidence=item["remedy"]
        disp=item["disposition"].casefold()
        if "bail" in disp and "grant" in disp:
            tag="Bail granted"
        elif "dismiss" in disp:
            tag="Dismissed"
        elif "allowed" in disp and not UNSAFE_SCOPE.search(disp):
            tag="Allowed"
        else:
            return None
        remedy=safe_remedy(tag,evidence,facts)
        if not scope or not remedy:
            return None
        scoped.append(f"{scope}: {remedy}")
    return base, " ".join(scoped)


def solely_order_target(meta, text, facts):
    tags = source_actions(text)
    if len(tags)!=1 or UNSAFE_SCOPE.search(text):
        return None
    tag = next(iter(tags))
    baseline=LABELS.get(meta["verdict"])
    if tag != baseline:
        if not (tag=="Bail granted" and baseline=="Allowed" and BAIL.search(facts)) and not (
            tag=="Bail refused" and baseline=="Dismissed" and BAIL.search(facts)):
            return None
    if tag=="Dismissed" and OTHER_DIRECTIONS.search(text):
        return None
    if tag=="Allowed" and any(x in normalized(text).split() for x in ("restore","reinstated","directed","restrained","modify","modified")):
        return None
    if tag.startswith("Bail ") and not BAIL.search(facts):
        return None
    remedy=safe_remedy(tag,text,facts)
    return (tag,remedy) if remedy else None


def build(out):
    train, val, test = (split(*s) for s in (("train",2901),("val",273),("test",284)))
    assert not (train.keys() & (val.keys() | test.keys()) or val.keys() & test.keys())
    split_files=[DATA / f"{name}{suffix}.jsonl" for name in ("val","test") for suffix in ("","_meta")]
    before={p.name:file_hash(p) for p in split_files}
    excluded={normalized(facts) for _,facts in list(val.values())+list(test.values())}
    ids=train.keys() | val.keys() | test.keys()
    corpus = ROOT / "output/court_judgments/cleaned_judgments.jsonl.gz"
    with gzip.open(corpus,"rt",encoding="utf8") as stream:
        docs = {d["judgment_id"]:d for line in stream if (d:=json.loads(line))["judgment_id"] in ids}
    held_sources={key for jid in val.keys() | test.keys()
                  if jid in docs and (key:=document_key(docs[jid]))[0]}
    held_texts={normalized(docs[jid]["full_text"]) for jid in val.keys() | test.keys() if jid in docs}
    reviews=json.loads(REVIEWS.read_text(encoding="utf8"))
    assert reviews.keys() <= train.keys()
    verified=json.loads(VERIFIED.read_text(encoding="utf-8"))
    assert verified.keys() <= train.keys()
    lookup,sections=provisions()
    accepted, metadata, withheld=[],[],[]
    counts=Counter(); verdicts=Counter(); seen=set(); seen_docs=set()
    def emit(jid, meta, facts, doc, operative, statutes, verdict, remedy, verification, recovery_rule=None):
        assert verdict in KEYS and operative in doc["full_text"]
        law="\n\n".join(f"[{i}] {s['label']}\n{s['excerpt']}" for i,s in enumerate(statutes,1))
        prompt=f"CASE FACTS:\n{facts}\n\nSTATUTE EXCERPTS:\n{law}\n\nDecide the case."
        answer={"applicable_law":list(range(1,len(statutes)+1)),"verdict":verdict,"remedy":remedy}
        accepted.append({"messages":[{"role":"system","content":SYSTEM},
            {"role":"user","content":prompt},{"role":"assistant","content":json.dumps(answer,ensure_ascii=False)}]})
        metadata.append({"judgment_id":jid,"court":doc["court"],"source_url":doc["source_url"],
            "legacy_verdict":meta["verdict"],"verdict":verdict,"remedy":remedy,
            "verification":verification,
            **({"recovery_rule":recovery_rule} if recovery_rule else {}),
            "operative_passage":operative,"statutes":[{k:v for k,v in s.items() if k!="excerpt"} for s in statutes],
            **({"reviewed_outcomes":reviews[jid]["outcomes"],
                "remedy_evidence":reviews[jid].get("remedy_evidence")} if jid in reviews else {})})
        counts[metadata[-1]["verification"]]+=1
        verdicts[verdict]+=1
    for jid,(meta,facts) in train.items():
        doc=docs.get(jid)
        if not doc:
            withheld.append({"judgment_id":jid,"reason":"source_judgment_missing"})
            continue
        key=document_key(doc)
        same_text=sha256(normalized(doc["full_text"]).encode()).hexdigest()
        is_reviewed=jid in reviews or jid in verified
        def reject(reason):
            withheld.append({"judgment_id":jid,"reviewed":is_reviewed,"reason":reason})
        if normalized(facts) in excluded or (key[0] and key in held_sources) or normalized(doc["full_text"]) in held_texts:
            reject("duplicates_held_out")
            continue
        if same_text in seen_docs or normalized(facts) in seen:
            reject("duplicates_training")
            continue
        override=verified.get(jid)
        if override:
            start=doc["full_text"].rfind(override["order_start"])
            end=doc["full_text"].find(override["order_end"],max(start,0))
            if start < 0 or end < start:
                raise ValueError(f"Reviewed order anchors missing for {jid}")
            operative=doc["full_text"][start:end+len(override["order_end"])]
            if "fact_addition" in override or "fact_replacement" in override:
                if override["fact_quote"] not in doc["full_text"][:start]:
                    raise ValueError(f"Reviewed pre-decision fact not found for {jid}")
                if "fact_replacement" in override:
                    facts=override["fact_replacement"]
                else:
                    facts=f"{facts}\n{override['fact_addition']}"
        else:
            operative=candidate_order(doc)
        if not operative:
            reject("no_clear_operative_passage")
            continue
        # Reject facts quoting a current-case disposition from this passage.
        outcome_terms = {normalized(m[0]) for m in OPERATIVE.finditer(operative) if len(normalized(m[0]).split())>=4}
        if any(f" {term} " in f" {normalized(facts)} " for term in outcome_terms):
            reject("operative_language_in_facts")
            continue
        if override:
            target=override["verdict"],override["remedy"]
        elif is_reviewed:
            target=annotated_target(reviews[jid],operative,facts)
        else:
            target=solely_order_target(meta,operative,facts)
        if not target:
            reject("outcome_or_remedy_needs_review")
            continue
        if override and (checked_statute:=override.get("statute")):
            excerpt=checked_statute["excerpt"]
            statute_id=checked_statute["id"]
            if checked_statute["citation"] not in doc["full_text"]:
                raise ValueError(f"Reviewed statute citation not found for {jid}")
            if checked_statute.get("judgment_quote"):
                reference=doc["full_text"]
                label=checked_statute["label"]
                source_url=doc["source_url"]
                kind="statute_quoted_in_judgment"
            else:
                section=sections[statute_id]
                reference=section.text
                label=section.label
                source_url=section.source_url
                kind=None
            if not all(part.strip() in reference for part in excerpt.split("\n[...]\n")):
                raise ValueError(f"Reviewed statute excerpt not found for {jid}")
            statutes=[{"id":statute_id,"label":label,"excerpt":excerpt,
                       "subsections":checked_statute["subsections"],"source_url":source_url,
                       **({"provenance":kind} if kind else {})}]
        else:
            statutes=resolve_law(lookup,meta,facts,doc,operative)
        if not statutes:
            reject("no_corroborated_statute_excerpt")
            continue
        verdict,remedy=target
        method="reviewed_and_source_checked" if is_reviewed else "rule_checked_against_order"
        emit(jid,meta,facts,doc,operative,statutes,verdict,remedy,method)
        seen.add(normalized(facts))
        seen_docs.add(same_text)

    def priority(row):
        jid=row["judgment_id"]
        meta,facts=train[jid]
        if BAIL_REQUEST.search(facts):
            return 0
        if meta["verdict"]=="Case Remanded":
            return 1
        if PLURAL.search(facts):
            return 2
        return 3

    kept_withheld=[]
    recovery_counts=Counter()
    for row in sorted(withheld,key=priority):
        jid=row["judgment_id"]
        if row["reason"] in {"duplicates_held_out","duplicates_training","source_judgment_missing","operative_language_in_facts"}:
            kept_withheld.append(row)
            continue
        meta,facts=train[jid]
        doc=docs[jid]
        fact_key=normalized(facts)
        text_key=sha256(normalized(doc["full_text"]).encode()).hexdigest()
        if fact_key in seen or text_key in seen_docs:
            kept_withheld.append({**row,"reason":"duplicates_training"})
            continue
        result=recover(meta,facts,doc["full_text"],LABELS.get(meta["verdict"]))
        if not result:
            kept_withheld.append(row)
            continue
        verdict,remedy,operative,rule=result
        outcome_terms={normalized(match[0]) for match in OPERATIVE.finditer(operative)
                       if len(normalized(match[0]).split())>=4}
        if any(f" {term} " in f" {fact_key} " for term in outcome_terms):
            kept_withheld.append({**row,"reason":"operative_language_in_facts"})
            continue
        statutes=resolve_law(lookup,meta,facts,doc,operative,bail_decision=verdict.startswith("Bail "))
        if not statutes:
            kept_withheld.append({**row,"reason":"no_corroborated_statute_excerpt"})
            continue
        emit(jid,meta,facts,doc,operative,statutes,verdict,remedy,"expanded_order_check",rule)
        recovery_counts[rule]+=1
        seen.add(fact_key)
        seen_docs.add(text_key)
    withheld=kept_withheld
    dropped=Counter(row["reason"] for row in withheld)
    assert len(accepted)==len(metadata)>0 and len(accepted)+len(withheld)==len(train)
    assert {m["judgment_id"] for m in metadata}.isdisjoint(val.keys() | test.keys())
    assert before=={p.name:file_hash(p) for p in split_files}
    report={"source_training_cases":len(train),"emitted_training_cases":len(accepted),"withheld_cases":len(withheld),
        "validation_cases":len(val),"test_cases":len(test),"held_out_sha256":before,
        "by_verification":dict(counts),"verdicts":dict(verdicts),"withheld_reasons":dict(dropped),
        "reviewed_cases_in_source":len(reviews.keys() | verified.keys()),
        "recovery_rules":dict(recovery_counts)}
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("train",accepted),("train_meta",metadata),("withheld",withheld)):
        temp=out/f"{name}.jsonl.tmp"
        with temp.open("w",encoding="utf-8",newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row,ensure_ascii=False)+"\n")
        temp.replace(out/f"{name}.jsonl")
    (out/"manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=DEST)
    args=parser.parse_args()
    if args.out_dir.resolve()==DATA:
        parser.error("use a new directory so the existing splits stay intact")
    build(args.out_dir)
