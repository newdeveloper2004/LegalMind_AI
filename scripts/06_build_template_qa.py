"""Build the script-made (template) part of the PakLex Q&A sub-dataset.

Plan 1, Step 1 in PLAN.md. No AI is used: every pair is built from one specific
PakLex record and keeps its exact source text, so the pairs are correct by design
and form the trusted test set.

  Type 1  law_lookup    Constitution Articles and statute sections (number <-> title,
                         Part/Chapter, fundamental rights, amendments, verbatim text)
  Type 2  legal_issue   Issue statements written by judges ("the question for
                         determination is whether ...") -> the court's reasoning
  Type 3  laws_applied  Statutes / precedents a judgment cites

Output: output/qa/template_qa.jsonl and output/logs/template_qa_report.txt

Usage:
    python scripts/06_build_template_qa.py [--seed 42] [--samples 3]
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.qa_common import (  # noqa: E402
    ARTICLES, CONSTITUTION, JUDGMENTS, OUT, PRIORITY_ACTS, QA_DIR, SCHEDULES, STATUTES,
    cap_words, clean_chapter, norm, strip_brackets,
)
from utils.text_cleaner import TextCleaner  # noqa: E402

# How many statute sections outside the priority Acts get a (single) title lookup
OTHER_ACT_LOOKUPS = 600
# Per priority-Act section: one heading question, plus verbatim text with this probability
STATUTE_VERBATIM_SHARE = 0.30
# Verbatim-text answers only for sections/Articles of this length
VERBATIM_MIN, VERBATIM_MAX = 15, 350
# Share of law-lookup questions also written in Roman Urdu
ROMAN_URDU_SHARE = 0.20
# source_text cap for lookups whose answer only uses the heading
SOURCE_CAP_WORDS = 1500

COURT_SHORT = {
    "Supreme Court of Pakistan": "Supreme Court of Pakistan",
    "Lahore High Court": "Lahore High Court",
    "Sindh High Court": "Sindh High Court",
    "Islamabad High Court": "Islamabad High Court",
}

cleaner = TextCleaner()


# =========================================================================== helpers
def lower_first(s):
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


def good_title(title, number):
    t = title.strip()
    if not t or len(t) < 4 or t == number.strip():
        return False
    if t.lower() in {"omitted", "repealed", "deleted", "preamble"}:
        return False
    if re.fullmatch(r"[\W\d_]+", t) or len(t.split()) > 25:
        return False
    return True


def is_omitted(title, text):
    s = (title + " " + text[:80]).lower()
    return bool(re.search(r"\b(omitted|repealed)\b", s)) and len(text.split()) < 25


class Builder:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.records = []
        self.counters = Counter()
        self.skips = Counter()
        self.methods = Counter()      # how each legal_issue pair was answered
        self.seen_q = set()

    def pick(self, options):
        return self.rng.choice(options)

    def add(self, prefix, **rec):
        key = re.sub(r"\W+", " ", rec["question"].lower()).strip()
        if key in self.seen_q:
            self.skips["duplicate question"] += 1
            return
        self.seen_q.add(key)
        self.counters[prefix] += 1
        base = {
            "qa_id": f"QA-{prefix}-{self.counters[prefix]:06d}",
            "qa_type": "", "agent": "general", "question": "", "answer": "",
            "language": "English", "legal_area": "", "source_type": "", "source_ids": [],
            "source_text": "", "citations_in_answer": [], "generation_method": "template",
            "generator_model": "", "judge_score": None,
        }
        base.update(rec)
        self.records.append(base)

    # ======================================================================= TYPE 1
    def constitution(self):
        rows = list(csv.DictReader(open(ARTICLES, encoding="utf-8-sig")))
        fr = []
        for r in rows:
            num = r["article_number"].strip()
            title = strip_brackets(r["article_title"])
            text = norm(r["article_text"])
            if num == "Preamble" or not good_title(title, num) or is_omitted(title, text):
                self.skips["constitution: omitted/no title"] += 1
                continue
            art = f"Article {num}"
            cite = [f"{art}, {CONSTITUTION}"]
            src = cap_words(text, SOURCE_CAP_WORDS)
            part = f"Part {r['part_number']} ({strip_brackets(r['part_title']).title()})" if r["part_number"] else ""
            chap = (f"Chapter {r['chapter_number']} ({clean_chapter(strip_brackets(r['chapter_title']))})"
                    if r["chapter_number"] and r["chapter_title"] else "")
            where = ", ".join(x for x in (part, chap) if x)
            common = dict(qa_type="law_lookup", agent="general", legal_area="Constitutional Law",
                          source_type="constitution", source_ids=[r["article_id"]],
                          citations_in_answer=cite)
            heading_src = f"{art}. {title}. " + src

            # title -> number
            q = self.pick([
                f"Which Article of the Constitution of Pakistan deals with '{title}'?",
                f"Under which Article of the 1973 Constitution is '{title}' provided for?",
                f"What is the Article number for '{title}' in the Constitution of Pakistan?",
            ])
            ans = f"{art} of the Constitution of Pakistan, 1973 deals with '{title}'."
            if where:
                ans += f" It is in {where}."
            self.add("LOOKUP", question=q, answer=ans, source_text=heading_src, **common)

            # number -> title / location
            q = self.pick([
                f"What is {art} of the Constitution of Pakistan about?",
                f"What subject does {art} of the 1973 Constitution cover?",
                f"What is the heading of {art} of the Constitution?",
            ])
            ans = f"{art} of the Constitution of Pakistan is titled '{title}'."
            if where:
                ans += f" It falls in {where}."
            self.add("LOOKUP", question=q, answer=ans, source_text=heading_src, **common)

            # Roman Urdu variant
            if self.rng.random() < ROMAN_URDU_SHARE * 2:
                q = self.pick([
                    f"Pakistan ke aain ka kaunsa Article '{title}' ke baare mein hai?",
                    f"Constitution mein '{title}' ka zikr kis Article mein hai?",
                ])
                ans = f"Pakistan ke 1973 ke aain mein {art} ('{title}') is mamle se mutaliq hai."
                if part:
                    ans += f" Yeh {part} mein hai."
                self.add("LOOKUP", question=q, answer=ans, language="Roman Urdu",
                         source_text=heading_src, **{**common, "agent": "citizen_advisory"})

            # verbatim text
            if VERBATIM_MIN <= len(text.split()) <= VERBATIM_MAX:
                q = self.pick([
                    f"What does {art} of the Constitution of Pakistan say?",
                    f"Quote {art} ({title}) of the 1973 Constitution.",
                    f"What is the text of {art} of the Constitution?",
                ])
                self.add("LOOKUP", question=q, answer=f"{art} ({title}) reads: {text}",
                         source_text=text, **common)

            # fundamental rights / directive principles
            if r["is_fundamental_right"] == "True":
                fr.append((num, title, r["article_id"]))
                q = self.pick([f"Is {art} of the Constitution a fundamental right?",
                               f"Does {art} ({title}) form part of the Fundamental Rights chapter?"])
                self.add("LOOKUP", question=q,
                         answer=f"Yes. {art} ({title}) is in Part II, Chapter 1 of the Constitution of "
                                f"Pakistan, which sets out the Fundamental Rights (Articles 8 to 28).",
                         source_text=heading_src, **common)
            elif r["is_directive_principle"] == "True":
                q = f"Is {art} ({title}) a fundamental right or a Principle of Policy?"
                self.add("LOOKUP", question=q,
                         answer=f"{art} ({title}) is a Principle of Policy (Part II, Chapter 2, Articles 29 "
                                f"to 40), not a fundamental right.",
                         source_text=heading_src, **common)

            # amendments
            if r["amendment_number"] and r["amendment_year"]:
                amend = norm(r["amendment_number"])
                q = self.pick([f"Has {art} of the Constitution of Pakistan been amended?",
                               f"Which amendment last changed {art} ({title}) of the Constitution?"])
                ans = (f"Yes. The amendment footnotes to {art} ({title}) in the official Pakistan Code text "
                       f"refer most recently to the {amend} ({r['amendment_year']}).")
                self.add("LOOKUP", question=q, answer=ans,
                         source_text=heading_src, **common)

        # one list question on fundamental rights
        if fr:
            listing = "; ".join(f"Article {n} ({t})" for n, t, _ in fr)
            self.add("LOOKUP", qa_type="law_lookup", agent="general", legal_area="Constitutional Law",
                     source_type="constitution", source_ids=[i for _, _, i in fr],
                     question="Which Articles of the Constitution of Pakistan contain the Fundamental Rights?",
                     answer=f"The Fundamental Rights are in Part II, Chapter 1 of the Constitution of Pakistan, "
                            f"1973: {listing}.",
                     source_text=listing,
                     citations_in_answer=[f"Article {n}, {CONSTITUTION}" for n, _, _ in fr])

        # schedules
        for s in csv.DictReader(open(SCHEDULES, encoding="utf-8-sig")):
            title = strip_brackets(s["schedule_title"])
            if not title:
                continue
            name = s["schedule_number"] if s["schedule_number"] == "Annex" else f"{s['schedule_number']} Schedule"
            self.add("LOOKUP", qa_type="law_lookup", agent="general", legal_area="Constitutional Law",
                     source_type="constitution", source_ids=[s["schedule_id"]],
                     question=f"What does the {name} of the Constitution of Pakistan contain?",
                     answer=f"The {name} of the Constitution of Pakistan, 1973 contains: {title}.",
                     source_text=cap_words(norm(s["schedule_text"]), SOURCE_CAP_WORDS),
                     citations_in_answer=[f"{name}, {CONSTITUTION}"])

    def statutes(self):
        rows = list(csv.DictReader(open(STATUTES, encoding="utf-8-sig")))
        others = []
        for r in rows:
            act = norm(r["act_name"])
            num = norm(r["section_number"])
            title = strip_brackets(r["section_title"])
            text = norm(r["section_text"])
            if not re.fullmatch(r"\d+[A-Z]{0,3}(-[A-Z])?", num, re.I):
                self.skips["statute: non-numeric section"] += 1
                continue
            if not good_title(title, num) or is_omitted(title, text):
                self.skips["statute: omitted/no title"] += 1
                continue
            if act in PRIORITY_ACTS:
                self._statute_pairs(r, act, num, title, text, full=True)
            else:
                others.append((r, act, num, title, text))
        self.rng.shuffle(others)
        for item in others[:OTHER_ACT_LOOKUPS]:
            self._statute_pairs(*item, full=False)

    def _statute_pairs(self, r, act, num, title, text, full):
        sec = f"Section {num}"
        if act == "Qanun-e-Shahadat Order 1984":
            sec = f"Article {num}"
        cite = [f"{sec}, {act}"]
        chapter = clean_chapter(r["chapter"])
        common = dict(qa_type="law_lookup", agent="general", legal_area=r["legal_area"] or "Other",
                      source_type="statute", source_ids=[r["section_id"]], citations_in_answer=cite)
        heading_src = f"{sec}. {title}. " + cap_words(text, SOURCE_CAP_WORDS)
        unit = "Article" if sec.startswith("Article") else "section"
        where = f" It is in {chapter}." if chapter else ""

        # Roman Urdu (priority Acts only) or English heading question, one per section
        if full and self.rng.random() < ROMAN_URDU_SHARE:
            q = self.pick([f"{act} ka kaunsa {unit} '{title}' ke baare mein hai?",
                           f"'{title}' ka qanoon {act} ke kis {unit} mein hai?"])
            ans = f"{act} ka {sec} ('{title}') is mamle se mutaliq hai."
            self.add("LOOKUP", question=q, answer=ans, language="Roman Urdu",
                     source_text=heading_src, **{**common, "agent": "citizen_advisory"})
        elif not full or self.rng.random() < 0.5:
            # title -> number
            q = self.pick([
                f"Which {unit} of the {act} deals with '{title}'?",
                f"Under the {act}, which {unit} covers '{title}'?",
                f"Where in the {act} is '{title}' provided for?",
            ])
            self.add("LOOKUP", question=q, answer=f"{sec} of the {act} deals with '{title}'.{where}",
                     source_text=heading_src, **common)
        else:
            # number -> title
            q = self.pick([f"What is {sec} of the {act} about?",
                           f"What is the heading of {sec} of the {act}?",
                           f"What subject does {sec} of the {act} deal with?"])
            self.add("LOOKUP", question=q, answer=f"{sec} of the {act} is titled '{title}'.{where}",
                     source_text=heading_src, **common)
        if not full:
            return

        # verbatim text
        if VERBATIM_MIN <= len(text.split()) <= VERBATIM_MAX and self.rng.random() < STATUTE_VERBATIM_SHARE:
            q = self.pick([f"What does {sec} of the {act} provide?",
                           f"What is the text of {sec} ({title}) of the {act}?",
                           f"What does the {act} say in {sec}?"])
            self.add("LOOKUP", question=q, answer=f"{sec} of the {act} ({title}) provides: {text}",
                     source_text=text, **common)

    # ======================================================================= TYPE 2
    ISSUE_RX = re.compile(
        r"(?:(?:the|this|a|sole|only|short|main|core|moot|precise|real|primary|pivotal|crucial|legal|"
        r"important|central|key|basic|limited|narrow|first|second|controversial)\s+)+"
        r"(?:questions?|issues?|points?|controvers(?:y|ies)|crux(?:\s+of\s+the\s+matter)?)"
        r"(?:\s+(?:of\s+law|for\s+(?:determination|consideration|decision|adjudication)|"
        r"involved(?:\s+in\s+(?:this|the\s+present|these|the\s+instant)\s+\w+)?|"
        r"before\s+(?:us|this\s+court|the\s+court|me)|"
        r"(?:which|that)\s+(?:arises?|requires?|needs?|falls?|has|have)[^.]{0,60}?|"
        r"(?:requiring|needing)\s+(?:determination|consideration|adjudication)|"
        r"to\s+be\s+(?:determined|decided|considered|answered|resolved)[^.]{0,30}?|"
        r"in\s+(?:this|the\s+present|these|the\s+instant)\s+\w+))?"
        r"\s*(?:,\s*therefore,\s*)?(?:is|was|are|were|remains)\s*(?:that\s+)?(?:as\s+to\s+)?"
        r"[,:\-—]?\s*(?:that\s+)?(?:as\s+to\s+)?(whether|if)\b",
        re.I)
    # looser: "the question that arises in this appeal is whether", "an important issue arising ... whether"
    ISSUE_RX2 = re.compile(
        r"\b(?:questions?|issues?|points?|controversy)\b(?:\s+(?!whether)\w+){0,12}?\s+"
        r"(?:is|was|are|were|arises?|arising|arose)\b(?:\s+(?!whether)[\w,]+){0,5}?\s*[,:\-—]?\s*"
        r"(?:as\s+to\s+)?(whether)\b",
        re.I)
    # the issue belongs to another (cited) case, or is a statutory illustration
    FOREIGN_ISSUE = re.compile(r"(\bsupra\b|['’]s\s+case|\bin\s+the\s+case\s+of\b|\bin\s+the\s+cited\s+case|"
                               r"\bin\s+that\s+case\b|\bthe\s+august\s+supreme\s+court\b|\billustration|"
                               r"\bwere\s+under\s+consideration\b|\bin\s+the\s+said\s+(?:case|judgment)\b|"
                               r"\bbefore\s+(?:the\s+)?(?:Hon['’]?ble\s+|august\s+)?(?:Supreme\s+Court|apex\s+court|"
                               r"House\s+of\s+Lords|Federal\s+Court|Division\s+Bench|Full\s+Bench|Larger\s+Bench)\s+"
                               r"(?:was|were|had\s+been)\b|"
                               r"\b(?:19|20)\d{2}\s+(?:PLD|SCMR|MLD|PTD|CLC|CLD|YLR|PLC|PCr|P\s?Cr|NLR)\b|"
                               r"\b(?:PLD|SCMR)\s+(?:19|20)\d{2}\b)", re.I)
    # the window after the issue is just the next item of a list of issues
    LIST_ITEM = re.compile(r"^\W*(?:\(?(?:[ivx]{1,5}|\d{1,2}|[a-h])[.)]\s*)?whether\b", re.I)
    # statute text quoted in the judgment: "(6) Where a question arises as to whether ... shall be decided"
    STATUTORY = re.compile(r"^\s*(?:\(\w{1,4}\)|\d{1,3}[.)])\s|^\W*(?:where|if|when|in\s+case)\s+(?:any|a)\s+"
                           r"(?:question|dispute|issue)|\bshall\s+be\s+(?:decided|referred|determined)\b", re.I)
    ILLUSTRATION_PARTY =re.compile(r"(?<![\w.])[ABCXYZ](?=[\s,’'])(?!\.)")
    QUOTE_CUES = re.compile(r"(held|observed|reproduced|as under|as follows|following terms|"
                            r"in the case of|laid down|ruled|it was held)\W*$", re.I)
    CONCLUSION_RX = re.compile(
        r"(answer(?:ed)?\s+(?:to\s+(?:the|this)\s+question\s+)?(?:is\s+)?in\s+the\s+(?:negative|affirmative)|"
        r"\bwe\s+(?:therefore\s+)?hold\b|\bit\s+is\s+(?:therefore\s+)?held\b|\bwe\s+are\s+of\s+the\s+(?:considered\s+)?"
        r"(?:view|opinion)\b|\bi\s+am\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)\b|"
        r"this\s+court\s+is\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)\b|\bin\s+view\s+of\s+the\s+above\b|"
        r"for\s+what\s+has\s+been\s+discussed|for\s+the\s+(?:foregoing|above)\s+reasons|"
        r"(?-i:\b(?:Consequently|Resultantly)\b)|"
        r"\b(?:is|are)\s+(?:accordingly\s+|therefore\s+|thus\s+)?decided\s+(?:in\s+(?:the\s+)?(?:favour|negative|affirmative)|against)|"
        r"\banswered\s+in\s+(?:the\s+)?(?:negative|affirmative))", re.I)
    # the operative order at the end of a judgment: "... is dismissed", "are hereby set aside"
    DISPOSAL = re.compile(
        r"\b(?:is|are|stands?|stood|be|being|hereby|accordingly|therefore|thus|hence|consequently)\s+"
        r"(?:\w+\s+){0,3}?(?:dismissed|allowed|accepted|set\s*-?\s*aside|remanded|acquitted|disposed\s+of|quashed|"
        r"declined|converted\s+into\s+appeals?|maintained|upheld|answered\s+in\s+(?:the\s+)?(?:negative|affirmative)|"
        r"(?:not\s+)?confirmed|decreed|struck\s+down|declared|modified|partly\s+allowed)\b", re.I)
    PRAYER = re.compile(r"Hon['‟’]?ble\s+Court\s+may|it\s+is\s+(?:most\s+)?(?:humbly\s+)?prayed|may\s+kindly|"
                        r"(?:^|\s)[ivx]{1,5}\.\s", re.I)
    SIGNATURE = re.compile(r"\b(Approved\s+for\s+reporting|Announced\s+in|Judge\s+Judge|JUDGE\s+JUDGE|"
                           r"CHIEF\s+JUSTICE|Islamabad,?\s+the|Lahore,?\s+the|\(\s*[A-Z][A-Z .]{4,}\))")
    # numbered lists of framed issues / questions of law: "(i) Whether ...? OPP"
    LIST_Q = re.compile(r"(?:(?<=[\s:;.\-—])|^)(?:\(?(?:[ivx]{1,5}|\d{1,2}|[a-h])[.)]\s*)?"
                        r"(Whether\b((?:(?![.!]\s+[A-Z])[^?\n]){20,600})\?)"
                        r"\s*(?:\(?\s*(?:O\.?P\.?[PDR]\.?|Onus[^.?]{0,40})\s*\)?)?")
    # 'Issue No.1', 'Issues No.1 & 2', 'issues Nos.3 to 5', 'Question No.(ii)'
    ISSUE_REF = re.compile(r"\b(?:Issues?|Points?|Questions?)\s*(?:No[s]?\.?|Number[s]?)\s*"
                           r"((?:\(?\d{1,2}\)?(?:\s*(?:,|&|and|to|-)\s*)?){1,6})(?![\d/])", re.I)
    ABBREV = re.compile(r"(?:\b(?:No|Nos|Mr|Mrs|Ms|Mst|Dr|Ch|Sh|Syed|S|Sec|Art|Rs|vs|v|etc|i\.e|e\.g|Cr|Crl|"
                        r"P|C|J|Hon|Ltd|Pvt|Co|St|Govt|Dept|W\.P|Crl\.A|[A-Z]))$")

    def _sentence_end(self, text, start, limit=1500):
        """Index just after the sentence that begins at `start` (closing quote included)."""
        for m in re.finditer(r"[.?][”\"’']?(?=\s+[A-Z“\"(]|\s*\n|\s*$)", text[start:start + limit]):
            pos = start + m.end()
            if text[start + m.start()] == ".":
                before = text[max(start, start + m.start() - 10):start + m.start()]
                if self.ABBREV.search(before):
                    continue
            return pos
        return -1

    def _sentence_start(self, text, idx):
        """Start of the sentence containing idx: after the last '. ', '.” ', '? ', ': ' or newline
        within 250 chars (else idx itself)."""
        lo = max(0, idx - 250)
        cut = -1
        for m in re.finditer(r"[.?:][”\"’']?\s|\n", text[lo:idx]):
            if m.group(0)[0] == "." and self.ABBREV.search(text[max(0, lo + m.start() - 10):lo + m.start()]):
                continue
            cut = lo + m.end()
        return cut if cut >= 0 else idx

    def _sentences(self, text, start, max_words, para_min=60):
        """Whole sentences from `start` until max_words, or a paragraph break after para_min words.
        Returns (text, start_of_first_sentence, end)."""
        out, pos, words = [], start, 0
        while pos < len(text) and text[pos] in " \n”\"’.…":   # leftover closing quote / ellipsis
            pos += 1
        first = pos
        while words < max_words:
            while pos < len(text) and text[pos] in " \n":
                pos += 1
            end = self._sentence_end(text, pos)
            if end < 0:
                break
            s = text[pos:end].strip()
            if out and words + len(s.split()) > max_words * 1.3:
                break
            out.append(s)
            words += len(s.split())
            pos = end
            if text[end:end + 2] == "\n\n" and words >= para_min:
                break
        return " ".join(out), first, pos

    def _inside_quote(self, text, idx, reach=1200):
        """True if idx is inside a quotation that opened recently (an opening mark within `reach` chars
        that is not closed before idx). A stray unclosed mark far back (PDF artefact) is ignored."""
        para_start = text.rfind("\n\n", 0, idx) + 1
        prefix = text[para_start:idx]
        last_open, last_close = prefix.rfind("“"), prefix.rfind("”")
        if last_open > last_close and len(prefix) - last_open < reach:
            return True
        if prefix.count('"') % 2 == 1 and len(prefix) - prefix.rfind('"') < reach:
            return True
        return bool(self.QUOTE_CUES.search(text[max(0, idx - 60):idx].strip()))

    def _final_order(self, text, after):
        """The operative order at the end of the judgment (last disposal sentences, signatures removed)."""
        tail_start = max(after, len(text) - 2500)
        tail = text[tail_start:]
        cut = self.SIGNATURE.search(tail)
        if cut:
            tail = tail[:cut.start()]
        sents, pos = [], 0
        while pos < len(tail):          # abbreviation-aware split ('Addl. District Judge')
            end = self._sentence_end(tail, pos)
            if end < 0:
                break
            if tail[pos:end].strip():
                sents.append(tail[pos:end].strip())
            pos = end
        picked = []
        for s in reversed(sents):
            n = len(s.split())
            if (self.DISPOSAL.search(s) and 6 <= n <= 120 and not re.search(r"[“”\"]", s)
                    and (s[:1].isupper() or s[:1] in "(" or s[:1].isdigit())):
                picked.insert(0, s)
                if len(picked) == 2:
                    break
            elif picked:
                break
        if not picked:
            return ""
        out = " ".join(picked)
        if re.search(r"(?:following|these|under)\s+terms\s*[:\-–—]|[:]\s*[-–—]?\s*$|\(i\)\.?$", out):
            return ""     # the actual terms follow in a list that was not captured
        return out if " ".join(out.split()) in " ".join(text[tail_start:].split()) else ""

    MAX_ISSUES_PER_JUDGMENT = 3

    def legal_issues(self, judgments):
        for j in judgments:
            if j.get("is_scanned_pdf") or j["word_count"] < 300:
                continue
            text = j["full_text"]
            # pending: candidates whose conclusion cue was not found
            state = {"used": 0, "taken": [], "pending": []}
            self._stated_issues(j, text, state)
            self._issue_lists(j, text, state)
            pending = state["pending"]
            if state["used"] == 0 and len(pending) == 1:
                # a judgment that decides one issue answers it in its final order
                issue_sentence, clause, reasoning, s_start, r_end = pending[0]
                order = self._final_order(text, r_end)
                if order:
                    self.methods["final order (single-issue judgment)"] += 1
                    self._issue_pair(j, issue_sentence, clause, reasoning, order,
                                     text[s_start:r_end].strip() + "\n[...]\n" + order, final_order=True)
                    continue
            self.skips["issue: no conclusion by the court found"] += len(pending)

    def _overlaps(self, state, a, b):
        return any(a < y and x < b for x, y in state["taken"])

    def _reject(self, text, s_start, m_end, issue_sentence, clause):
        """Reason to drop an issue candidate, or None."""
        n_clause = len(clause.split())
        if not 5 <= n_clause <= 90 or "”" in clause[:3]:
            return "clause length"
        if self.STATUTORY.search(issue_sentence):
            return "quoted statutory provision"
        if self.FOREIGN_ISSUE.search(issue_sentence) or self.ILLUSTRATION_PARTY.search(clause):
            return "belongs to cited case/illustration"
        if re.search(r"\b(?:no|not|never)\s+(?:such\s+)?(?:question|issue)", text[s_start:m_end], re.I):
            return "negated ('no question arises')"
        if len(issue_sentence.split()) > 130:
            return "sentence too long"
        if re.search(r"\b(?:you|your)\b", clause, re.I):
            return "question put to a witness/accused"
        return None

    def _weak(self, reasoning):
        return (len(reasoning.split()) < 40 or reasoning.lstrip()[:1] in "“\""
                or self.LIST_ITEM.search(reasoning))

    def _stated_issues(self, j, text, state):
        """'The question for determination is whether ...' written in the court's own words."""
        matches = sorted(list(self.ISSUE_RX.finditer(text)) + list(self.ISSUE_RX2.finditer(text)),
                         key=lambda m: m.start())
        for m in matches:
            if state["used"] >= self.MAX_ISSUES_PER_JUDGMENT:
                return
            if any(a <= m.end() <= b for a, b in state["taken"]):
                continue          # same sentence already used (both patterns hit it)
            if m.start() < 300 or self._inside_quote(text, m.start()):
                self.skips["issue: in quotation/header"] += 1
                continue
            s_start = self._sentence_start(text, m.start())
            s_end = self._sentence_end(text, m.start())
            if s_end < 0:
                self.skips["issue: no sentence end"] += 1
                continue
            issue_sentence = text[s_start:s_end].strip()
            clause = text[m.end():s_end].strip(" ,:;-—").rstrip(".?")
            reason = self._reject(text, s_start, m.end(), issue_sentence, clause)
            if reason:
                self.skips[f"issue: {reason}"] += 1
                continue
            state["taken"].append((s_start, s_end))
            reasoning, _, r_end = self._sentences(text, s_end, 150)
            if self._weak(reasoning):
                self.skips["issue: weak reasoning window"] += 1
                continue
            conclusion, c_end = self._find_conclusion(text, r_end)
            if not conclusion:
                state["pending"].append((issue_sentence, clause, reasoning, s_start, r_end))
                continue
            state["used"] += 1
            self.methods["stated issue + conclusion"] += 1
            self._issue_pair(j, issue_sentence, clause, reasoning, conclusion, text[s_start:c_end].strip())

    def _issue_lists(self, j, text, state):
        """Framed issues / questions of law: '(i) Whether ...? OPP', each taken up later as 'Issue No.1'."""
        items = [m for m in self.LIST_Q.finditer(text) if m.start() > 300]
        groups, cur = [], []
        for m in items:
            if cur and m.start() - cur[-1].end() > 500:
                groups.append(cur)
                cur = []
            cur.append(m)
        if cur:
            groups.append(cur)
        for g in groups:
            if self._inside_quote(text, g[0].start()):
                self.skips["issue list: in quotation"] += len(g)
                continue
            list_end = g[-1].end()
            refs = self._issue_refs(text, list_end) if len(g) > 1 else {}
            used_refs = set()
            for k, m in enumerate(g, 1):
                if state["used"] >= self.MAX_ISSUES_PER_JUDGMENT:
                    return
                s_start, s_end = m.start(1), m.end(1)
                if self._overlaps(state, s_start, s_end):
                    continue
                issue_sentence, clause = m.group(1), m.group(2).strip(" ,:;-—")
                reason = self._reject(text, s_start, s_start, issue_sentence, clause)
                if reason:
                    self.skips[f"issue list: {reason}"] += 1
                    continue
                state["taken"].append((s_start, s_end))
                if len(g) == 1:
                    start, window = list_end, 12000
                else:
                    rm = refs.get(k)
                    if not rm:
                        self.skips["issue list: item not taken up as 'Issue No.k'"] += 1
                        continue
                    if rm.start() in used_refs:
                        # issues discussed together: one pair per discussion, so answers aren't duplicated
                        self.skips["issue list: discussed together with an earlier item"] += 1
                        continue
                    used_refs.add(rm.start())
                    start = max(self._sentence_start(text, rm.start()), list_end)
                    later = [r.start() for r in refs.values() if r.start() > rm.start()]
                    window = (min(later) - start) if later else 6000
                reasoning, _, r_end = self._sentences(text, start, 150)
                if self._weak(reasoning):
                    self.skips["issue list: weak reasoning window"] += 1
                    continue
                conclusion, c_end = self._find_conclusion(text, r_end, max(0, min(window, 12000) - (r_end - start)))
                if not conclusion:
                    if len(g) == 1:
                        state["pending"].append((issue_sentence, clause, reasoning, s_start, r_end))
                    else:
                        self.skips["issue list: no conclusion for this item"] += 1
                    continue
                state["used"] += 1
                self.methods["framed issue / question of law"] += 1
                src = issue_sentence + "\n[...]\n" + text[start:c_end].strip()
                self._issue_pair(j, issue_sentence, clause, reasoning, conclusion, src)

    def _issue_refs(self, text, after):
        """{issue number: first 'Issue No...' reference after `after` that names it (not in a quotation)}."""
        refs = {}
        for r in self.ISSUE_REF.finditer(text, after):
            if self._inside_quote(text, r.start()):
                continue
            nums = [int(n) for n in re.findall(r"\d{1,2}", r.group(1))]
            if re.search(r"\bto\b|-", r.group(1)) and len(nums) == 2 and nums[0] < nums[1] <= nums[0] + 9:
                nums = list(range(nums[0], nums[1] + 1))
            for n in nums:
                refs.setdefault(n, r)
        return refs

    def _find_conclusion(self, text, start, window=12000):
        """First sentence(s) after `start` where the court states its own view (not a quotation)."""
        for cm in self.CONCLUSION_RX.finditer(text, start, min(len(text), start + window)):
            if self._inside_quote(text, cm.start()):
                continue
            cs = max(self._sentence_start(text, cm.start()), start)
            conclusion, first, c_end = self._sentences(text, cs, 90, para_min=0)
            if (len(conclusion.split()) < 8 or not conclusion[:1].isupper()
                    or re.search(r"[“”]|reproduced|as under|as follows|supra\)", conclusion)
                    or self.PRAYER.search(conclusion)):
                continue
            return conclusion, c_end
        return "", start

    def _case_label(self, j):
        title = norm(j.get("case_title"))
        bits = []
        if title and " v " in title and len(title) > 8:
            bits.append(title)
        if j.get("citation"):
            bits.append(norm(j["citation"]).split("[")[0].split(",")[0].strip())
        label = ", ".join(bits) if bits else f"the judgment {j['judgment_id']}"
        year = (j.get("date_decided") or "")[:4] or (str(j["year"]) if j.get("year") else "")
        court = COURT_SHORT.get(j["court"], j["court"])
        return label, court, year

    def _issue_pair(self, j, issue_sentence, clause, reasoning, conclusion, src, final_order=False):
        label, court, year = self._case_label(j)
        when = f" ({year})" if year else ""
        q = self.pick([
            f"In {label}, the {court}{when} had to decide whether {clause}. How did the court deal with this question?",
            f"What was the {court}'s reasoning in {label}{when} on whether {clause}?",
            f"The legal question before the {court} in {label} was whether {clause}. What did the court say?",
            f"How did the {court} answer whether {clause} (in {label}{when})?",
        ])
        issue_sentence = " ".join(issue_sentence.split())
        ans = (f"The court framed the issue as follows: \"{issue_sentence}\" "
               f"Its reasoning began: {' '.join(reasoning.split())} "
               + ("The court's final order: " if final_order else "The court concluded: ")
               + " ".join(conclusion.split()))
        self.add("ISSUE", qa_type="legal_issue", agent="judicial_simulation", question=q, answer=ans,
                 legal_area=j.get("legal_area") or "Other", source_type="judgment",
                 source_ids=[j["judgment_id"]], source_text=src,
                 citations_in_answer=[label])

    # ======================================================================= TYPE 3
    def laws_applied(self, judgments, known_acts, target=1500):
        known = {self._act_key(a): a for a in known_acts}
        pool = [j for j in judgments if not j.get("is_scanned_pdf")]
        self.rng.shuffle(pool)
        made = 0
        for j in pool:
            if made >= target:
                break
            label, court, year = self._case_label(j)
            if label.startswith("the judgment "):
                continue
            text = j["full_text"]
            when = f" ({year})" if year else ""

            laws, articles = [], []
            for s in j.get("statutes_cited") or []:
                ma = re.fullmatch(r"Article\s+(\d+[A-Z]?)\s+of\s+the\s+Constitution", s)
                if ma:
                    articles.append(f"Article {ma.group(1)}")
                    continue
                act = known.get(self._act_key(s))
                if act and act not in laws:
                    laws.append(act)
            precedents = [p for p in j.get("precedents_cited") or []
                          if " ".join(p.split()) in " ".join(text.split())]

            options = []
            if len(laws) + len(articles) >= 1:
                options.append("laws")
            if len(precedents) >= 2:
                options.append("precedents")
            if not options:
                continue
            kind = self.pick(options)
            if kind == "laws":
                items = laws + [f"{a} of the Constitution of Pakistan" for a in articles]
                q = self.pick([
                    f"Which laws did the {court} refer to in {label}{when}?",
                    f"Which statutes and constitutional provisions were cited in {label}{when}?",
                    f"In {label}, which legislation did the {court} mention?",
                ])
                ans = f"In {label}, the {court} referred to: " + "; ".join(items) + "."
                cites = laws + [f"{a}, {CONSTITUTION}" for a in articles]
                src = self._snippets(text, [self._search_term(x) for x in laws + articles])
            else:
                items = precedents[:12]
                q = self.pick([
                    f"Which precedents were cited in {label}{when}?",
                    f"What earlier judgments did the {court} refer to in {label}?",
                    f"Name the reported cases cited by the {court} in {label}{when}.",
                ])
                more = f" (and {len(precedents) - 12} more)" if len(precedents) > 12 else ""
                ans = f"The {court} in {label} cited: " + "; ".join(items) + more + "."
                cites = items
                src = self._snippets(text, items)
            if not src:
                self.skips["laws_applied: no source snippet"] += 1
                continue
            made += 1
            self.add("LAWS", qa_type="laws_applied", agent="judicial_simulation", question=q, answer=ans,
                     legal_area=j.get("legal_area") or "Other", source_type="judgment",
                     source_ids=[j["judgment_id"]], source_text=src, citations_in_answer=cites)

    @staticmethod
    def _act_key(name):
        name = name.lower().replace("’", "'")
        name = re.sub(r"\b(the|of|and|west|pakistan)\b|[^a-z0-9 ]", " ", name)
        return " ".join(name.split())

    @staticmethod
    def _search_term(item):
        """Words to locate a law in the judgment text (judgments rarely use the full name)."""
        abbrev = {"Pakistan Penal Code 1860": r"P\.?P\.?C|Penal Code",
                  "Code of Criminal Procedure 1898": r"Cr\.?\s?P\.?C|Criminal Procedure",
                  "Code of Civil Procedure 1908": r"\bC\.?P\.?C|Civil Procedure",
                  "Qanun-e-Shahadat Order 1984": r"Qanun-e-Shahadat"}
        if item in abbrev:
            return re.compile(abbrev[item])
        m = re.match(r"(.*?)\s*(\d{4})?$", item)
        words = m.group(1).split()
        return re.compile(r"\s*,?\s*".join(re.escape(w) for w in words[-4:]), re.I)

    @staticmethod
    def _snippets(text, terms, width=120, limit=12):
        out = []
        for t in terms[:limit]:
            m = t.search(text) if hasattr(t, "search") else re.search(re.escape(t), text)
            if not m:
                continue
            a, b = max(0, m.start() - width), min(len(text), m.end() + width)
            out.append("... " + " ".join(text[a:b].split()) + " ...")
        return "\n".join(out)


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--samples", type=int, default=3, help="samples per type printed at the end")
    args = ap.parse_args()

    b = Builder(args.seed)
    print("Type 1: Constitution ...")
    b.constitution()
    print("Type 1: statutes ...")
    b.statutes()

    print("Loading judgments ...")
    with open(JUDGMENTS, encoding="utf-8") as f:
        judgments = [json.loads(line) for line in f]
    print("Type 2: legal issues ...")
    b.legal_issues(judgments)
    print("Type 3: laws applied ...")
    known_acts = {norm(r["act_name"]) for r in csv.DictReader(open(STATUTES, encoding="utf-8-sig"))}
    b.laws_applied(judgments, known_acts)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = QA_DIR / "template_qa.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in b.records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ report
    by_type = Counter(r["qa_type"] for r in b.records)
    by_lang = Counter(r["language"] for r in b.records)
    by_src = Counter(r["source_type"] for r in b.records)
    by_area = Counter(r["legal_area"] for r in b.records)
    lines = ["PakLex template Q&A report", "=" * 40, f"Total pairs: {len(b.records)}", "",
             "By type:"] + [f"  {k:15s} {v:6d}" for k, v in by_type.most_common()]
    lines += ["", "By language:"] + [f"  {k:15s} {v:6d}" for k, v in by_lang.most_common()]
    lines += ["", "By source type:"] + [f"  {k:15s} {v:6d}" for k, v in by_src.most_common()]
    lines += ["", "By legal area:"] + [f"  {k:20s} {v:6d}" for k, v in by_area.most_common()]
    lines += ["", "legal_issue answered by:"] + [f"  {k:40s} {v:6d}" for k, v in b.methods.most_common()]
    lines += ["", "Skipped candidates:"] + [f"  {k:40s} {v:6d}" for k, v in b.skips.most_common()]
    report = "\n".join(lines)
    (OUT / "logs" / "template_qa_report.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved {len(b.records)} pairs to {out_path}")

    groups = defaultdict(list)
    for r in b.records:
        groups[r["qa_type"]].append(r)
    rng = random.Random(args.seed + 1)
    for t, recs in groups.items():
        print(f"\n######## {t} samples")
        for r in rng.sample(recs, min(args.samples, len(recs))):
            print(f"[{r['qa_id']}] ({r['language']}) {r['source_ids'][:3]}")
            print("Q:", r["question"])
            print("A:", cap_words(r["answer"], 120))
            print()


if __name__ == "__main__":
    main()
