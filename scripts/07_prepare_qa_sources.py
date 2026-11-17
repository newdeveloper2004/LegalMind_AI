"""Prepare the AI instructions (prompts) for the AI-made Q&A types.

Plan 1, Step 2 in PLAN.md. Picks PakLex sources and writes one self-contained
instruction per source for an open model on Kaggle (Step 3). Nothing here calls a
model; the output is only uploaded to Kaggle.

  Type 4  citizen_advice     statute sections / fundamental rights -> a citizen's question + advice
  Type 5  statute_explain    a section or Article explained in plain words
  Type 6  contract_analysis  a contract clause checked against Contract Act / TPA / Sale of Goods ...
  Type 7  judicial_reasoning start + end of a judgment -> facts as a question, decision + reasons as answer

Every prompt carries its source_ids and the exact source_text the model sees, so
script 08 can check each generated answer against it.

Output:
  output/qa/prompts.jsonl         all prompts (upload to Kaggle)
  output/qa/prompts_pilot.jsonl   50 stratified prompts for the model pilot
  output/logs/qa_prompts_report.txt

Usage:
    python scripts/07_prepare_qa_sources.py [--seed 42] [--scale 1.0] [--show 1]
"""

import argparse
import json
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.qa_common import (  # noqa: E402
    ARTICLES, CONSTITUTION, JUDGMENTS, OUT, PRIORITY_ACTS, QA_DIR, STATUTES,
    cap_words, norm, provision_label, read_csv, strip_brackets,
)

TEMPLATE_QA = QA_DIR / "template_qa.jsonl"

# --------------------------------------------------------------------------- targets
# Raised ~25% above PLAN.md (7,000) because script 08 will delete part of the output,
# and type 7 raised most to make up for the small template legal_issue set (855).
TARGETS = {"citizen_advice": 3500, "statute_explain": 1800, "contract_analysis": 1200,
           "judicial_reasoning": 2400}
# Type 4 quotas by legal area (sum = 3,500). Unused quota moves to "fill" areas.
CITIZEN_AREAS = {"Criminal Law": 750, "Employment Law": 600, "Family Law": 450, "Property Law": 350,
                 "Constitutional Law": 300, "Tenancy Law": 300, "Contract Law": 250,
                 "Data Protection": 250, "Consumer Law": 250}
CITIZEN_FILL = ["Criminal Law", "Employment Law", "Property Law", "Contract Law"]
ROMAN_URDU_SHARE = {"citizen_advice": 0.30, "statute_explain": 0.15, "contract_analysis": 0.10,
                    "judicial_reasoning": 0.0}
MAX_REUSE = {"citizen_advice": 3, "statute_explain": 1, "contract_analysis": 3}
CONTRACT_ACTS = {"Contract Act 1872": None, "Specific Relief Act 1877": None,
                 "Transfer of Property Act 1882": ["lease (rent) agreement", "agreement to sell a house",
                                                   "mortgage deed", "gift deed"],
                 "Sale of Goods Act 1930": ["sale agreement for goods", "supply contract", "distribution agreement"],
                 "Partnership Act 1932": ["partnership deed"],
                 "Arbitration Act 1940": ["construction contract", "supply contract", "service agreement"],
                 "Negotiable Instruments Act 1881": ["loan agreement", "business credit agreement"]}
GENERAL_CONTRACTS = ["lease (rent) agreement", "employment contract", "loan agreement", "service agreement",
                     "sale agreement for goods", "construction contract", "supply contract",
                     "agreement to sell a house", "franchise agreement", "software development contract"]
COURT_QUOTA = {"Supreme Court of Pakistan": 600, "Lahore High Court": 1000, "Islamabad High Court": 700,
               "Sindh High Court": 100}

STATUTE_MIN, STATUTE_MAX = 30, 700           # words in a usable section
RIGHTS_MAX = 1200                            # fundamental-rights Articles may be longer
RIGHTS_REUSE = 6                             # few rights, many citizen questions about them
JUDG_HEAD, JUDG_TAIL = 650, 550              # words shown from a judgment

MAX_TOKENS = {"citizen_advice": 700, "statute_explain": 700, "contract_analysis": 800,
              "judicial_reasoning": 900}
AGENT = {"citizen_advice": "citizen_advisory", "statute_explain": "general",
         "contract_analysis": "contract_analysis", "judicial_reasoning": "judicial_simulation"}
PREFIX = {"citizen_advice": "CITIZEN", "statute_explain": "EXPLAIN", "contract_analysis": "CONTRACT",
          "judicial_reasoning": "REASON"}

# sections that rarely make a useful question
NON_SUBSTANTIVE_TITLE = re.compile(
    r"short\s+title|commencement|\bextent\b|^application|definitions?|interpretation|\brepeal|savings?\b|"
    r"power\s+to\s+make\s+rules|^rules\b|regulations?$|removal\s+of\s+difficult|^indemnity\b|validation|"
    r"transitional|^amendment\s+of|act\s+to\s+override|overriding\s+effect|schedule|^omitted|^repealed",
    re.I)
# what ordinary people ask about (+) vs. machinery of government (-), for ranking type 4 / 6 sources
CITIZEN_PLUS = re.compile(
    r"\b(punish\w*|imprisonment|fine|entitled|right|rights|wages?|salary|maintenance|dower|mehr|divorce|talaq|"
    r"khula|custody|guardian|minor|marriage|rent|tenant|landlord|lease|evict\w*|deposit|bail|arrest\w*|"
    r"complaint|compensation|damages|refund|cheat\w*|fraud|harass\w*|defamation|threat\w*|hurt|theft|"
    r"injur\w*|consumer|defective|goods|buyer|seller|employee|worker|workman|dismiss\w*|leave|gratuity|"
    r"overtime|hours|child|women|woman|wife|husband|inherit\w*|property|possession|agreement|contract|"
    r"void|breach|privacy|information|identity|stalking|liable|free|discriminat\w*)\b", re.I)
CITIZEN_MINUS = re.compile(
    r"\b(commission|board|authority|registrar|federal\s+government|provincial\s+government|gazette|"
    r"notification|telegraph|postal|officer\s+in\s+charge|inspector|director|chairman|secretary|"
    r"appointment\s+of|returns?|audit|budget|fund|bye-laws|delegat\w*)\b", re.I)
CONTRACT_PLUS = re.compile(
    r"\b(agreement|contract|void|voidable|consideration|breach|compensation|penalty|lease|lessee|lessor|rent|"
    r"buyer|seller|goods|price|partner\w*|arbitrat\w*|guarantee|indemnity|deposit|advance|forfeit\w*|"
    r"interest|promise|condition|warranty|delivery|terminat\w*|notice)\b", re.I)
MILITARY = re.compile(r"\b(Army|Air Force|Navy|Frontier Corps|Rangers|Coast Guards?|Marines?)\b.*Act|"
                      r"Armed Forces", re.I)
RULE_WORDS = re.compile(r"\b(shall|may|entitled|liable|punish|void|voidable|right|not\s+be|must|unlawful|"
                        r"offence|prohibited|deemed)\b", re.I)

PERSONAS = ["tenant renting a flat", "landlord", "factory worker", "domestic worker", "housewife",
            "university student", "shopkeeper", "small business owner", "farmer", "taxi driver",
            "government employee", "retired pensioner", "overseas Pakistani", "young woman", "father of three",
            "widow", "daily-wage labourer", "online seller", "school teacher", "private company employee"]
STYLES = ["describing their own situation in the first person", "as a short direct question",
          "worried, explaining what happened and asking what to do", "asking about their rights",
          "asking on behalf of a relative"]
EXPLAIN_VARIANTS = ["What does {cite} mean?", "Explain {cite} in simple words.",
                    "What is {cite} about, in plain language?", "How does {cite} work?"]
CLAUSE_ANGLES = ["valid and enforceable", "not enforceable (void, voidable or unlawful) under the SOURCE",
                 "partly enforceable or risky, so it needs to be changed"]
VERDICTS = ["Appeal Allowed", "Appeal Dismissed", "Petition Accepted", "Petition Dismissed",
            "Case Remanded", "Acquitted", "Convicted", "Order Modified"]

SYSTEM = (
    "You write question-answer pairs for PakLex, a dataset of Pakistani law.\n"
    "Rules:\n"
    "1. Use ONLY the SOURCE text given. Do not add any law, section, Article, case, fee, deadline, "
    "office or fact that is not in it.\n"
    "2. Every legal statement in the answer must be supported by the SOURCE.\n"
    "3. Cite provisions exactly as written under CITE.\n"
    "4. If the SOURCE does not allow a good, fully supported pair, reply {\"skip\": true, \"reason\": \"...\"}.\n"
    "5. Reply with ONE JSON object only. No markdown, no text before or after it."
)
LANG = {
    "English": "Write the question and the answer in simple, clear English. Explain any legal term you use.",
    "Roman Urdu": (
        "Write the question AND the answer in Roman Urdu: everyday Pakistani Urdu typed in English (Latin) "
        "letters, the way people in Pakistan write on WhatsApp.\n"
        "  - Latin letters ONLY. Never use Urdu/Arabic script, not even for one word.\n"
        "  - Use Pakistani Urdu words, NOT Hindi words. Say: qanoon, adalat, haq, ikhtiyar, shohar, biwi, "
        "mulazim, malik, saza, jurmana, mutabiq, zaroori, ijazat, shikayat, faisla, darkhwast, wakeel, maloomat. "
        "Never say: anusaar, vyakti, adhikar, dhara, patni, pati, vichar, sambandh, upyog, nyay, yadi, "
        "prakar, vishesh, sampark, bhugtan, karyakal.\n"
        "  - Keep names of laws, Section/Article numbers and common terms (FIR, bail, court, contract, rent, "
        "notice, cheque) in English.\n"
        "  - Short, simple, grammatical sentences; the question must make sense on its own.\n"
        "  Style sample (copy the style, NOT the content): \"Is qanoon ke mutabiq, agar mulazim ko waqt par "
        "tankhwah na mile to woh shikayat kar sakta hai. Behtar hai ke aap kisi wakeel se mashwara karein.\""),
}


OMISSION = re.compile(r"\s*\[\s*\*[\s*]*\]")
BODY_START = re.compile(r"\b(?:J\s?U\s?D\s?G\s?M\s?E\s?N\s?T|JUDGEMENT|O\s?R\s?D\s?E\s?R)\b\s*[:.\-—]?"
                        r"|\bJ\.\s*[-—:]|\bC\.?J\.\s*[-—:]|\bBrief\s+facts\b|\bFacts\s+of\s+the\s+case\b", re.I)


def source_text(text):
    """Statute text as shown to the model: omission markers '[* * *]' removed."""
    return norm(OMISSION.sub("", text))


def judgment_body(text, max_skip_words=1200):
    """Skip the cause-title header: start at the last 'JUDGMENT'/'ORDER'/'J.-' cue in the opening part."""
    flat = " ".join(text.split())
    limit = len(" ".join(flat.split(" ")[:max_skip_words]))
    cues = [m for m in BODY_START.finditer(flat, 0, limit)
            if m.group(0).strip(" :.-—").replace(" ", "").isupper()
            or m.group(0).startswith(("Brief", "BRIEF", "Facts", "FACTS"))]
    if not cues:
        return flat
    m = cues[-1]
    # 'Brief facts ...' belongs to the body; for 'JUDGMENT' / 'J.-' start after the cue
    start = m.start() if m.group(0)[:1].lower() in "bf" else m.end()
    return flat[start:].strip()


def citizen_score(s):
    blob = s["title"] + " " + s["title"] + " " + s["text"][:1500]
    return len(set(m.lower() for m in CITIZEN_PLUS.findall(blob))) - 2 * len(CITIZEN_MINUS.findall(s["title"])) \
        - len(CITIZEN_MINUS.findall(s["text"][:600])) + (2 if s["priority"] else 0)


def contract_score(s):
    blob = s["title"] + " " + s["text"][:1500]
    return len(set(m.lower() for m in CONTRACT_PLUS.findall(blob)))


# =========================================================================== builder
class PromptBuilder:
    def __init__(self, seed, scale):
        self.rng = random.Random(seed)
        self.targets = {k: round(v * scale) for k, v in TARGETS.items()}
        self.scale = scale
        self.prompts = []
        self.counts = Counter()
        self.notes = []

    def lang(self, qa_type):
        return "Roman Urdu" if self.rng.random() < ROMAN_URDU_SHARE[qa_type] else "English"

    def add(self, qa_type, language, legal_area, source_type, source_ids, source_text, cite, user, meta):
        self.counts[qa_type] += 1
        self.prompts.append({
            "prompt_id": f"P-{PREFIX[qa_type]}-{self.counts[qa_type]:06d}",
            "qa_type": qa_type, "agent": AGENT[qa_type], "language": language, "legal_area": legal_area,
            "source_type": source_type, "source_ids": source_ids, "source_text": source_text,
            "cite": cite, "meta": meta, "max_tokens": MAX_TOKENS[qa_type],
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        })

    # ------------------------------------------------------------- sources
    def load_sections(self):
        """Substantive, active statute sections of a usable length."""
        out = []
        for r in read_csv(STATUTES):
            title = strip_brackets(r["section_title"])
            text = source_text(r["section_text"])
            n = len(text.split())
            if r["is_active"] != "True" or not STATUTE_MIN <= n <= STATUTE_MAX:
                continue
            if not title or NON_SUBSTANTIVE_TITLE.search(title) or not RULE_WORDS.search(text):
                continue
            if not re.fullmatch(r"\d+[A-Z]{0,3}(-[A-Z])?", norm(r["section_number"]), re.I):
                continue
            act = norm(r["act_name"])
            out.append({"id": r["section_id"], "act": act, "title": title, "text": text,
                        "area": r["legal_area"] or "Other", "priority": act in PRIORITY_ACTS,
                        "cite": f"{provision_label(act, norm(r['section_number']))}, {act}",
                        "type": "statute"})
        return out

    def load_articles(self, fundamental_only=False):
        out = []
        for r in read_csv(ARTICLES):
            num = r["article_number"].strip()
            title = strip_brackets(r["article_title"])
            text = source_text(r["article_text"])
            if num == "Preamble" or not title or re.search(r"omitted|repealed", title, re.I):
                continue
            if not STATUTE_MIN <= len(text.split()) <= (RIGHTS_MAX if fundamental_only else STATUTE_MAX):
                continue
            if fundamental_only and r["is_fundamental_right"] != "True":
                continue
            out.append({"id": r["article_id"], "act": CONSTITUTION, "title": title, "text": text,
                        "area": "Constitutional Law", "priority": True,
                        "cite": f"Article {num}, {CONSTITUTION}", "type": "constitution"})
        return out

    @staticmethod
    def source_block(src):
        return f"CITE: {src['cite']}\nTITLE: {src['title']}\nSOURCE:\n<<<\n{src['text']}\n>>>"

    def take(self, pool, n, reuse, shuffle=True):
        """n items from pool, each source used at most `reuse` times (spread evenly).
        With shuffle=False the pool order (a ranking) decides which sources come first."""
        pool = pool[:]
        if shuffle:
            self.rng.shuffle(pool)
        else:
            pool = pool[:max(1, -(-n // reuse))]       # best-ranked ceil(n/reuse) sources
            self.rng.shuffle(pool)
        picked = []
        for _ in range(reuse):
            for s in pool:
                if len(picked) >= n:
                    return picked
                picked.append(s)
        return picked

    # ======================================================================= TYPE 4
    def citizen_advice(self, sections, rights):
        t = "citizen_advice"
        by_area = defaultdict(list)
        for s in sections:
            by_area[s["area"]].append(s)
        by_area["Constitutional Law"] = rights          # only fundamental rights for citizens
        quotas = {a: round(q * self.scale) for a, q in CITIZEN_AREAS.items()}
        chosen, spare = [], 0
        for area, q in quotas.items():
            pool = by_area.get(area, [])
            reuse = RIGHTS_REUSE if area == "Constitutional Law" else MAX_REUSE[t]
            # most citizen-relevant first; sources must touch at least 2 citizen topics
            pool = [s for s in pool if area == "Constitutional Law"
                    or (citizen_score(s) >= 2 and not MILITARY.search(s["act"]))]
            pool.sort(key=lambda s: (-citizen_score(s), s["id"]))
            # prefer more distinct sources: use each once before reusing, if the pool is big enough
            reuse = reuse if len(pool) < q else 1
            got = self.take(pool, q, reuse, shuffle=False)
            if len(got) < q:
                self.notes.append(f"citizen_advice: {area} has {len(pool)} usable sources, "
                                  f"{len(got)}/{q} prompts; {q - len(got)} moved to fill areas")
                spare += q - len(got)
            chosen += got
        if spare:
            used = {s["id"] for s in chosen}
            fill_pool = [s for a in CITIZEN_FILL for s in by_area.get(a, [])
                         if s["id"] not in used and citizen_score(s) >= 2 and not MILITARY.search(s["act"])]
            fill_pool.sort(key=lambda s: (-citizen_score(s), s["id"]))
            chosen += self.take(fill_pool, spare, 1, shuffle=False)
        seen = Counter()
        for s in chosen:
            k = seen[s["id"]]
            seen[s["id"]] += 1
            language = self.lang(t)
            persona = PERSONAS[(zlib.crc32(s["id"].encode()) + 7 * k + self.rng.randrange(len(PERSONAS)))
                               % len(PERSONAS)]
            style = self.rng.choice(STYLES)
            user = (
                f"TASK: citizen legal advice.\n{self.source_block(s)}\n\n"
                f"Write ONE question that a {persona} in Pakistan might really ask, {style}, about a problem "
                f"that this provision deals with. Then write a helpful answer that:\n"
                f"- explains in plain words what the law says, using only the SOURCE;\n"
                f"- names the provision as \"{s['cite']}\";\n"
                f"- says what the person can do, only if the SOURCE gives a right, remedy, penalty or procedure;\n"
                f"- ends with one short sentence advising them to consult a lawyer for their specific case.\n"
                f"LANGUAGE: {LANG[language]}\n"
                f"LENGTH: question 15-60 words; answer 80-220 words.\n"
                f"Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"citations\": [\"{s['cite']}\"]}}"
            )
            self.add(t, language, s["area"], s["type"], [s["id"]], s["text"], [s["cite"]], user,
                     {"persona": persona, "style": style, "act": s["act"], "title": s["title"], "reuse": k})

    # ======================================================================= TYPE 5
    def statute_explain(self, sections, articles):
        t = "statute_explain"
        n = self.targets[t]
        n_const = round(n * 0.10)
        pool = [s for s in sections if s["priority"]]
        # spread over Acts: at most `cap` sections per Act
        by_act = defaultdict(list)
        for s in pool:
            by_act[s["act"]].append(s)
        cap = max(20, (n - n_const) // max(1, len(by_act)) * 2)
        balanced = []
        for act, items in by_act.items():
            self.rng.shuffle(items)
            balanced += items[:cap]
        chosen = self.take(balanced, n - n_const, 1) + self.take(articles, n_const, 1)
        if len(chosen) < n:
            extra = [s for s in pool if s not in chosen]
            chosen += self.take(extra, n - len(chosen), 1)
        for s in chosen:
            language = self.lang(t)
            q_hint = self.rng.choice(EXPLAIN_VARIANTS).format(cite=s["cite"])
            user = (
                f"TASK: explain a provision in simple words.\n{self.source_block(s)}\n\n"
                f"Question: \"{q_hint}\" (you may rephrase it naturally"
                f"{' in Roman Urdu' if language == 'Roman Urdu' else ''}).\n"
                f"Answer: explain the provision for a non-lawyer: what it says, who it applies to, its conditions, "
                f"any exceptions, explanations or provisos in the SOURCE, and the consequence. Then add one short "
                f"example situation starting with \"Example:\" that fits the SOURCE exactly.\n"
                f"LANGUAGE: {LANG[language]}\n"
                f"LENGTH: answer 100-250 words.\n"
                f"Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"citations\": [\"{s['cite']}\"]}}"
            )
            self.add(t, language, s["area"], s["type"], [s["id"]], s["text"], [s["cite"]], user,
                     {"act": s["act"], "title": s["title"]})

    # ======================================================================= TYPE 6
    def contract_analysis(self, sections):
        t = "contract_analysis"
        pool = [s for s in sections if s["act"] in CONTRACT_ACTS and contract_score(s) >= 1]
        pool.sort(key=lambda s: (-contract_score(s), s["id"]))
        chosen = self.take(pool, self.targets[t], MAX_REUSE[t], shuffle=False)
        counts = Counter(s["act"] for s in {s["id"]: s for s in chosen}.values())
        self.notes.append(f"contract_analysis: {len(pool)} usable sources; chosen by Act: "
                          + ", ".join(f"{a} {c}" for a, c in counts.most_common()))
        if len(chosen) < self.targets[t]:
            self.notes.append(f"contract_analysis: only {len(chosen)}/{self.targets[t]} prompts "
                              f"({len(pool)} sources x {MAX_REUSE[t]})")
        seen = Counter()
        for s in chosen:
            k = seen[s["id"]]
            seen[s["id"]] += 1
            language = self.lang(t)
            kinds = CONTRACT_ACTS[s["act"]] or GENERAL_CONTRACTS
            kind = self.rng.choice(kinds)
            angle = CLAUSE_ANGLES[(k + self.rng.randrange(3)) % 3]
            user = (
                f"TASK: contract clause check.\n{self.source_block(s)}\n\n"
                f"Write a realistic clause (1-3 sentences) from a Pakistani {kind} that this SOURCE directly "
                f"decides, written so that under the SOURCE the clause is {angle}. If this SOURCE cannot decide "
                f"such a clause, reply with skip.\n"
                f"Question: quote the whole clause and ask whether it is legal and enforceable.\n"
                f"Answer: begin with exactly one of \"Enforceable.\", \"Not enforceable.\" or \"Partly "
                f"enforceable.\", then explain why in at least 3 sentences using only the SOURCE and naming "
                f"\"{s['cite']}\", and, if the clause is not fully enforceable, suggest how to reword it. "
                f"An answer that is only the verdict is NOT acceptable.\n"
                f"LANGUAGE: {LANG[language]}\n"
                f"LENGTH: answer 80-220 words.\n"
                f"Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"verdict\": "
                f"\"Enforceable|Not enforceable|Partly enforceable\", \"citations\": [\"{s['cite']}\"]}}"
            )
            self.add(t, language, "Contract Law" if s["area"] == "Other" else s["area"], s["type"], [s["id"]],
                     s["text"], [s["cite"]], user,
                     {"contract_kind": kind, "intended_verdict": angle, "act": s["act"], "title": s["title"],
                      "reuse": k})

    # ======================================================================= TYPE 7
    def judicial_reasoning(self, judgments, used_ids):
        t = "judicial_reasoning"
        ok = [j for j in judgments
              if j["verdict"] not in ("Unknown", "") and not j.get("is_scanned_pdf")
              and j["word_count"] >= 500 and j["judgment_id"] not in used_ids]
        self.notes.append(f"judicial_reasoning: {len(ok)} eligible judgments "
                          f"(known verdict, >=500 words, not scanned, not used by template pairs)")
        by_court = defaultdict(lambda: defaultdict(list))
        for j in ok:
            by_court[j["court"]][j["verdict"]].append(j)
        chosen = []
        for court, quota in COURT_QUOTA.items():
            q = round(quota * self.scale)
            groups = by_court.get(court, {})
            for g in groups.values():
                self.rng.shuffle(g)
            # round-robin over verdicts so outcomes are balanced
            got, i = [], 0
            while len(got) < q and any(i < len(g) for g in groups.values()):
                for g in groups.values():
                    if i < len(g) and len(got) < q:
                        got.append(g[i])
                i += 1
            if len(got) < q:
                self.notes.append(f"judicial_reasoning: {court} only {len(got)}/{q}")
            chosen += got
        for j in chosen:
            words = judgment_body(j["full_text"]).split()
            if len(words) <= JUDG_HEAD + JUDG_TAIL + 100:
                head, tail = " ".join(words), ""
            else:
                head, tail = " ".join(words[:JUDG_HEAD]), " ".join(words[-JUDG_TAIL:])
            title = norm(j.get("case_title")) or j["judgment_id"]
            court = j["court"]
            src = head if not tail else f"{head}\n[...]\n{tail}"
            source = (f"BEGINNING OF JUDGMENT:\n<<<\n{head}\n>>>"
                      + (f"\nEND OF JUDGMENT:\n<<<\n{tail}\n>>>" if tail else ""))
            user = (
                f"TASK: facts to decision.\nCASE: {title} ({court}, {j['judgment_id']})\n{source}\n\n"
                f"Question (60-150 words): state the key facts and the legal dispute in neutral words, WITHOUT "
                f"revealing the outcome, and end with \"What did the court decide, and why?\".\n"
                f"Answer (120-250 words): begin with \"The {court}\" and state the decision, the main reasons "
                f"the court gave, and the laws or precedents it relied on. Use only the SOURCE; do not guess "
                f"anything in the omitted middle part.\n"
                f"decision: the one label from {VERDICTS} that matches the outcome in the SOURCE.\n"
                f"LANGUAGE: {LANG['English']}\n"
                f"Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"decision\": \"...\", "
                f"\"citations\": [\"laws or precedents named in your answer\"]}}"
            )
            self.add(t, "English", j.get("legal_area") or "Other", "judgment", [j["judgment_id"]], src,
                     [], user, {"court": court, "case_title": title, "rule_verdict": j["verdict"],
                                "case_type": j.get("case_type", "")})


def pilot_sample(prompts, n, seed):
    """n prompts spread over types (and languages within a type)."""
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for p in prompts:
        by_type[p["qa_type"]].append(p)
    per = {"citizen_advice": 16, "statute_explain": 11, "contract_analysis": 10, "judicial_reasoning": 13}
    out = []
    for t, k in per.items():
        items = by_type.get(t, [])
        ru = [p for p in items if p["language"] == "Roman Urdu"]
        en = [p for p in items if p["language"] == "English"]
        k_ru = min(len(ru), round(k * 0.4)) if ru else 0
        out += rng.sample(ru, k_ru) + rng.sample(en, min(len(en), k - k_ru))
    return out[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all targets (e.g. 0.1 for a test)")
    ap.add_argument("--show", type=int, default=1, help="example prompts printed per type")
    args = ap.parse_args()

    b = PromptBuilder(args.seed, args.scale)
    sections = b.load_sections()
    articles = b.load_articles()
    rights = b.load_articles(fundamental_only=True)
    print(f"Usable statute sections: {len(sections)}  Articles: {len(articles)}  fundamental rights: {len(rights)}")
    b.citizen_advice(sections, rights)
    b.statute_explain(sections, articles)
    b.contract_analysis(sections)

    with open(JUDGMENTS, encoding="utf-8") as f:
        judgments = [json.loads(line) for line in f]
    used = set()
    if TEMPLATE_QA.exists():
        with open(TEMPLATE_QA, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["source_type"] == "judgment":
                    used.update(r["source_ids"])
    b.judicial_reasoning(judgments, used)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((QA_DIR / "prompts.jsonl", b.prompts),
                       (QA_DIR / "prompts_pilot.jsonl", pilot_sample(b.prompts, 50, args.seed))):
        with open(path, "w", encoding="utf-8") as f:
            for p in rows:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"Saved {len(rows)} prompts to {path}")

    # ------------------------------------------------------------ report
    est_in = sum(len(p["messages"][1]["content"].split()) for p in b.prompts) * 1.4
    lines = ["PakLex AI prompt report (Plan 1, Step 2)", "=" * 44, f"Total prompts: {len(b.prompts)}", "",
             "By type (target):"]
    lines += [f"  {t:20s} {b.counts[t]:6d}  ({b.targets[t]})" for t in TARGETS]
    combo = Counter((p["qa_type"], p["language"]) for p in b.prompts)
    lines += ["", "By type and language:"] + [f"  {t:20s} {l:11s} {c:6d}" for (t, l), c in sorted(combo.items())]
    area = Counter(p["legal_area"] for p in b.prompts)
    lines += ["", "By legal area:"] + [f"  {a:20s} {c:6d}" for a, c in area.most_common()]
    distinct = len({p["source_ids"][0] for p in b.prompts})
    lines += ["", f"Distinct sources: {distinct}",
              f"Estimated input tokens: {est_in / 1e6:.1f} M (about {est_in / max(1, len(b.prompts)):.0f} per prompt)",
              "", "Notes:"] + [f"  - {n}" for n in b.notes]
    report = "\n".join(lines)
    (OUT / "logs" / "qa_prompts_report.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)

    shown = set()
    for p in b.prompts:
        if args.show and p["qa_type"] not in shown:
            shown.add(p["qa_type"])
            print(f"\n######## {p['prompt_id']} ({p['language']})\n{cap_words(p['messages'][1]['content'], 260)}")


if __name__ == "__main__":
    main()
