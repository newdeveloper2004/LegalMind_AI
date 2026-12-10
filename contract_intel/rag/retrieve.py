"""BM25 retrieval over statute sections + lookup of rule-linked sections (e.g. Contract Act s.27)."""
import re, os, json
from rank_bm25 import BM25Okapi
from statutes import load_statutes, HERE

STOP = set("the a an of to and or in on for by is are be shall may any this that with as at from it its not no".split())
tok = lambda s: [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP]

class StatuteIndex:
    def __init__(self, sections):
        self.sections = sections
        self.by_id = {s["id"].lower(): s for s in sections}
        with open(
            os.path.join(HERE, "fallback_sections.json"), encoding="utf-8"
        ) as source:
            fallback_sections = json.load(source)
        self.fallback = {s["id"].lower(): s for s in fallback_sections}
        self.bm = BM25Okapi([tok(s["act"] + " " + s["text"]) for s in sections])

    def search(self, query, k=3):
        sc = self.bm.get_scores(tok(query))
        idx = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [self.sections[i] for i in idx if sc[i] > 0]

    def find(self, act_substr, section_no):
        for s in self.sections:
            if act_substr.lower() in s["act"].lower() and s["section_no"] == str(section_no):
                return s
        if "contract act" in act_substr.lower():
            return self.fallback.get(f"contractact1872-s{section_no}")
        return None

    def get(self, sid):
        return self.by_id.get(str(sid).lower()) or self.fallback.get(str(sid).lower())

def build_index(path=None, colmap=None, act_filter=None):
    secs = load_statutes(path, colmap, act_filter)
    # always make sure the five rule-linked sections are searchable
    have = {s["id"].lower() for s in secs}
    extra = [s for s in json.load(open(os.path.join(HERE, "fallback_sections.json"), encoding="utf-8")) if s["id"].lower() not in have]
    return StatuteIndex(secs + extra if not any("contract act" in s["act"].lower() for s in secs) else secs)
