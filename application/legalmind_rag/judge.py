"""Judge Simulation helpers: find the law and the precedents for a set of case facts, and build the prompt in the
exact format the model was trained on (scripts/13_build_judgesim_data.py):

    CASE FACTS:\n...\n\nPRECEDENTS (retrieved):\n[P1] Court, year (id). Held: ... Verdict: ... Law: ...\n...
    \n\nRELEVANT LAW:\n<header>: <~150 words>\n...\n\nWrite the ruling.

Law = provisions named in the facts (looked up directly, as scripts/13 did for the gold law) + a reranked search of
statutes and the Constitution. Precedents = 5 different judgments; their cards come from
output/rag/precedent_cards.json (built by build_precedent_cards(): the Qwen-extracted key holding for 3,458
judgments, otherwise the judgment's verdict label and the closing part of its reasoning).
"""

import json
import os
import re
import sqlite3
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")                       # application/output (rag indexes)
DATA = os.path.join(os.path.dirname(ROOT), "output")    # repository output/ (dataset files, only for build_precedent_cards)
CARDS = os.path.join(OUT, "rag", "precedent_cards.json")

# same abbreviations as scripts/13_build_judgesim_data.py, plus a few common ones
ABBR = {"ppc": "Pakistan Penal Code", "crpc": "Code of Criminal Procedure", "cr.p.c": "Code of Criminal Procedure",
        "cpc": "Code of Civil Procedure", "c.p.c": "Code of Civil Procedure", "qso": "Qanun-e-Shahadat",
        "constitution": "Constitution", "ata": "Anti-Terrorism Act", "cnsa": "Control of Narcotic Substances Act"}
STOP = set("the a an and or of to in on for by with as at from is are was were be been this that these those it its "
           "he she his her they their which who whom under section article act court petitioner respondent case".split())

# "Section 302 PPC", "s.497 Cr.P.C.", "Article 199 of the Constitution", "section 9 of the Contract Act, 1872"
_PROV = re.compile(r"\b((?i:sections?|ss?\.|articles?|art\.))\s*(\d+[A-Za-z]?(?:-[A-Za-z])?)(?:\(\w+\))*"
                   r"((?:\s+(?:of\s+)?(?:the\s+)?[A-Z][\w.\-&]*(?:\s+[A-Z][\w.\-&]*|\s+of|,?\s+\d{4})*)?)")


def _numkey(n):
    """'337-A' / '337 A' / '337a' -> '337A' (the corpus stores section numbers without a hyphen)."""
    return re.sub(r"[\s\-.]", "", str(n)).upper()


def words(t, n):
    w = str(t).split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def toks(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w not in STOP and len(w) > 2]


def cited_provisions(facts):
    """Provision strings named in the facts, e.g. ['Section 302 PPC', 'Article 199 of the Constitution']."""
    out = []
    for m in _PROV.finditer(facts):
        s = f"{m.group(1)} {m.group(2)}{m.group(3) or ''}".strip(" ,.")
        if s not in out:
            out.append(s)
    return out


class LawIndex:
    """Direct lookup of 'Section N <Act>' / 'Article N' in the chunk store (whole section text, all parts)."""

    def __init__(self, db_path=os.path.join(OUT, "rag", "chunks.sqlite")):
        db = sqlite3.connect(db_path)
        self.by_num, self.arts, self.text = defaultdict(list), {}, defaultdict(list)
        for doc_id, doc_type, header, text, meta in db.execute(
                "SELECT doc_id, doc_type, header, text, meta FROM chunks WHERE doc_type IN ('statute','constitution') "
                "ORDER BY row"):
            self.text[doc_id].append(text)
            m = json.loads(meta)
            if m.get("part", 1) != 1:
                continue
            if doc_type == "statute":
                self.by_num[_numkey(m.get("section_number", ""))].append((m.get("act_name", ""), header, doc_id))
            else:
                self.arts[_numkey(m.get("article_number", ""))] = (header, doc_id)
        db.close()

    def find(self, provision):
        """(header, text, doc_id) or None. Same matching rule as scripts/13 (Act words must overlap >= 2)."""
        p = str(provision)
        m = re.search(r"\b(\d+(?:\s?-?\s?[A-Za-z])?)\b", p)
        if not m:
            return None
        num = _numkey(m.group(1))
        if re.search(r"\barticle|\bart\.|constitution", p, re.I) and num in self.arts:
            head, doc_id = self.arts[num]
            return head, " ".join(self.text[doc_id]), doc_id
        low = p.lower()
        for ab, full in ABBR.items():
            if re.search(rf"(?<![\w.]){re.escape(ab)}(?![\w])", low):
                low += " " + full.lower()
        best, score, need = None, 0, 2
        for act, head, doc_id in self.by_num.get(num, []):
            act_words = set(toks(act))
            s = len(act_words & set(toks(low)))
            if s > score:
                # all of a short Act name ("Contract Act" -> {contract}) counts as a match, else >= 2 words
                best, score, need = (head, " ".join(self.text[doc_id]), doc_id), s, min(2, len(act_words))
        return best if score and score >= need else None


def build_precedent_cards():
    """judgment_id -> {held, verdict, law, court, year}; Qwen rulings first, else the judgment's own fields."""
    rulings = {}
    path = os.path.join(DATA, "qa", "rulings_qwen14.jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("parse_ok") and r.get("parsed"):
                rulings[r["item_id"].removeprefix("R-")] = r["parsed"]
    cards, n_ruling = {}, 0
    for line in open(os.path.join(DATA, "court_judgments", "cleaned_judgments.jsonl"), encoding="utf-8"):
        j = json.loads(line)
        jid = j["judgment_id"]
        p = rulings.get(jid)
        if p:
            law = p.get("applicable_law")
            law = law if isinstance(law, str) else "; ".join(map(str, law or []))
            law = re.sub(r"[\[\]']", "", law)
            card = {"held": words(p.get("key_holding", ""), 60), "verdict": p.get("verdict", ""), "law": law[:200]}
            n_ruling += 1
        else:
            body = str(j.get("court_analysis") or "")
            if len(body.split()) < 20:
                body = " ".join(str(j.get("full_text", "")).split()[-90:])   # closing part: the order
            cited = j.get("statutes_cited")
            cited = cited if isinstance(cited, list) else []
            v = j.get("verdict", "")
            card = {"held": words(body, 60), "verdict": "" if v in ("Unknown", None) else v,
                    "law": "; ".join(map(str, cited[:3]))}
        card.update(court=j.get("court", ""), year=j.get("year", ""), title=j.get("case_title", ""))
        cards[jid] = card
    json.dump(cards, open(CARDS, "w", encoding="utf-8"), ensure_ascii=False)
    return len(cards), n_ruling


class JudgeHelper:
    def __init__(self, retriever, reranker=None):
        self.r, self.rerank = retriever, reranker
        self.law = LawIndex()
        self.cards = json.load(open(CARDS, encoding="utf-8")) if os.path.exists(CARDS) else {}

    def find_law(self, facts, k=4):
        """Provisions named in the facts first, then reranked search hits; at most k distinct provisions."""
        from .query import expand, topic_provisions
        out, seen = [], set()

        def add(hit, how, score=None):
            if hit and hit[2] not in seen and len(out) < k:
                seen.add(hit[2])
                out.append({"header": hit[0], "text": hit[1], "doc_id": hit[2], "how": how, "score": score})

        for prov in cited_provisions(facts):                  # 1) provisions the facts name
            add(self.law.find(prov), "named in the facts")
        topic = [self.law.find(p) for p in topic_provisions(facts)]   # 2) core law for the problem described
        if len(out) < k:
            q = expand(facts[:1500])
            cands = self.r.search(q, k=15, doc_types={"statute", "constitution"}, per_doc=1)
            if self.rerank:
                cands = self.rerank.rerank(q, cands)
            tt = [{"header": t[0], "text": t[1][:1500], "doc_id": t[2], "full": t[1]} for t in topic if t]
            if self.rerank and tt:
                tt = self.rerank.rerank(q, tt)
            for t in tt[:2]:
                add((t["header"], t["full"], t["doc_id"]), "core law for this kind of case", t.get("rerank"))
            good = [h for h in cands if not self.rerank or h.get("rerank", 1) >= self.rerank.law_min]
            for h in good + [h for h in cands if h not in good][:max(0, 2 - len(out) - len(good))]:
                add((h["header"], " ".join(self.law.text.get(h["doc_id"], [h["text"]])), h["doc_id"]),
                    "found by search", h.get("rerank"))
        return out[:k]

    def find_precedents(self, facts, k=5):
        cands = self.r.search(facts[:2000], k=12 if self.rerank else k, doc_types={"judgment"}, per_doc=1)
        if self.rerank:
            cands = self.rerank.rerank(facts[:1500], cands)
        out = []
        for h in cands[:k]:
            c = self.cards.get(h["doc_id"], {})
            out.append({"doc_id": h["doc_id"], "court": c.get("court") or h.get("court"), "year": c.get("year") or h.get("year"),
                        "title": c.get("title") or h.get("title", ""), "held": c.get("held") or words(h["text"], 60),
                        "verdict": c.get("verdict", ""), "law": c.get("law", ""), "source_url": h.get("source_url", ""),
                        "score": h.get("rerank")})
        return out

    @staticmethod
    def prompt(facts, precedents, law):
        cards = []
        for n, p in enumerate(precedents, 1):
            s = f"[P{n}] {p['court']}, {p['year']} ({p['doc_id']}). Held: {p['held']}"
            if p.get("verdict"):
                s += f" Verdict: {p['verdict']}."
            s += f" Law: {p['law'] or 'none named'}."
            cards.append(s)
        law_txt = "\n".join(f"{x['header']}: {words(x['text'], 150)}" for x in law) or "None provided."
        return (f"CASE FACTS:\n{facts.strip()}\n\nPRECEDENTS (retrieved):\n" + "\n".join(cards) +
                f"\n\nRELEVANT LAW:\n{law_txt}\n\nWrite the ruling.")
