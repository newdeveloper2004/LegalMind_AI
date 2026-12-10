"""LegalMind agent (LangGraph): Citizen Legal Q&A (with conversation memory) and Judge Simulation.

Citizen graph (one turn; memory per session_id through the checkpointer):
    start -> rewrite -> retrieve -> gate --(relevant)--> generate -> check -> finalize
                                         \--(not relevant)--> guard -> finalize      (no LegalMind call)
Judge graph:
    validate --(ok)--> gather -> generate -> check -> finalize
             \--(facts too short)--> finalize

* rewrite  : a follow-up ("and if he refuses?") becomes a standalone question; base model, only with history
* retrieve : hybrid search (20 candidates) -> reranker -> top 5, at least 2 of them statute/Constitution
* gate     : best reranker score < Reranker.answer_min -> no answer from the model
* guard    : base model decides "off-topic" vs "not covered by the sources" for the polite reply
* generate : LegalMind LoRA with the exact training system prompt + training prompt format; tokens are streamed
             through LangGraph's custom stream (stream_mode="custom")
* check    : ungrounded Section/Article citations, abstention, ruling sections, verdict label (legalmind_rag.checks)

    agent = LegalMindAgent()
    for kind, data in agent.chat_stream("session-1", "Can my landlord evict me for late rent?"):
        ...   # ("token", "text") ... then ("result", {...})
"""

import operator
import re
import time
from collections import Counter
from typing import Annotated, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, StateGraph

from . import checks
from . import llm as llm_mod
from .judge import JudgeHelper
from .prompts import ABSTAIN, DISCLAIMER, JUDGE_DISCLAIMER, SYSTEM
from .query import SEARCH_SYSTEM, clean_formal, expand, topic_provisions
from .retriever import Retriever

REWRITE_SYSTEM = ("You rewrite follow-up questions. Given a conversation and a new message, write ONE standalone "
                  "question. If the new message refers to the conversation (e.g. 'he', 'that', 'what if...'), add "
                  "the missing details from it. If the new message is about a different topic, return it UNCHANGED. "
                  "Output only the question, nothing else.")

# A message is treated as a follow-up only if it leans on the conversation: short and referring back
# ("and if he refuses?", "what about the deposit?"). A self-contained new question is never rewritten.
_FOLLOWUP_START = re.compile(r"^\s*(and|but|so|also|then|what if|what about|how about|and if|in that case|"
                             r"same|ok(ay)?|then what|why|how)\b", re.I)
_REFERS_BACK = re.compile(r"\b(he|she|it|they|him|her|them|his|its|their|this|that|these|those|there|such|"
                          r"the same|above|earlier|previous|instead)\b", re.I)


def looks_like_followup(q):
    words = q.split()
    if len(words) > 15:
        return False
    return bool(_FOLLOWUP_START.search(q) or (_REFERS_BACK.search(q) and len(words) <= 10))
GUARD_SYSTEM = ("Decide if a message asks about law, legal rights, legal procedure, courts, contracts, crimes, "
                "family, property, employment or government rules. Answer with exactly one word: LEGAL or OTHER.")
OFF_TOPIC = ("I can only help with questions about Pakistani law: your rights, legal procedures, statutes, the "
             "Constitution and court decisions. Please ask a legal question.")
NOT_COVERED = ("I could not find Pakistani law or court decisions in my sources that answer this question, so I "
               "won't guess. Try rephrasing it with more detail (what happened, where, which law), or consult a "
               "lawyer.")


def _source_view(h, n):
    return {"n": n, "chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "doc_type": h["doc_type"],
            "header": h["header"], "title": h.get("title", ""), "text": h["text"],
            "source_url": h.get("source_url", ""), "rerank": h.get("rerank"),
            "part": h.get("part", 1), "n_parts": h.get("n_parts", 1)}


class ChatState(TypedDict, total=False):
    question: str
    history: Annotated[list, operator.add]     # [{"q":..., "a":...}] accumulated across turns
    standalone: str
    search: str
    hits: list
    best: float
    prompt: str
    draft: str
    refused: Optional[str]                     # None | "off_topic" | "not_covered"
    warnings: list
    abstained: bool
    error: Optional[str]
    timings: dict


class JudgeState(TypedDict, total=False):
    facts: str
    votes: int
    warnings: list
    law: list
    precedents: list
    prompt: str
    draft: str
    samples: list
    error: Optional[str]
    result: dict
    timings: dict


class LegalMindAgent:
    def __init__(self, retriever=None, reranker=None, llm=None, k=5):
        self.r = retriever or Retriever()
        self.llm = llm or llm_mod.make()
        if reranker is None:
            from .reranker import AutoReranker
            reranker = AutoReranker(self.llm)
        self.rr = reranker
        self.k = k
        self.judge_helper = JudgeHelper(self.r, self.rr)
        self.memory = MemorySaver()
        self.chat_graph = self._build_chat()
        self.judge_graph = self._build_judge()

    def set_llm(self, llm):
        self.llm = llm
        if hasattr(self.rr, "set_llm"):
            self.rr.set_llm(llm)

    # ================================================================ citizen Q&A
    def _build_chat(self):
        g = StateGraph(ChatState)
        for n in ("start", "rewrite", "retrieve", "gate", "guard", "generate", "check", "finalize"):
            g.add_node(n, getattr(self, "c_" + n))
        g.set_entry_point("start")
        g.add_edge("start", "rewrite")
        g.add_edge("rewrite", "retrieve")
        g.add_edge("retrieve", "gate")
        g.add_conditional_edges("gate", lambda s: "guard" if s.get("refused") else "generate")
        g.add_edge("guard", "finalize")
        g.add_conditional_edges("generate", lambda s: "finalize" if s.get("error") else "check")
        g.add_edge("check", "finalize")
        g.add_edge("finalize", END)
        return g.compile(checkpointer=self.memory)

    def c_start(self, s: ChatState):
        # reset the per-turn fields (the checkpointer keeps the previous turn's values)
        return {"standalone": s["question"].strip(), "hits": [], "best": 0.0, "prompt": "", "draft": "",
                "refused": None, "warnings": [], "abstained": False, "error": None, "timings": {}}

    def c_rewrite(self, s: ChatState):
        hist = (s.get("history") or [])[-3:]
        if not hist or not looks_like_followup(s["question"]):
            return {}
        t0 = time.time()
        conv = "\n".join(f"User: {h['q']}\nLegalMind: {' '.join(h['a'].split()[:80])}" for h in hist)
        try:
            q = self.llm.chat(REWRITE_SYSTEM, f"CONVERSATION:\n{conv}\n\nFOLLOW-UP QUESTION: {s['question']}",
                              max_tokens=80, model=self.llm.base_model)
            q = q.strip().strip('"').split("\n")[0].strip() or s["question"]
            if len(q.split()) > 3 * len(s["question"].split()) + 25:      # rambling rewrite: don't trust it
                q = s["question"]
        except llm_mod.LLMError:
            q = s["question"]
        return {"standalone": q, "timings": {**s.get("timings", {}), "rewrite": round(time.time() - t0, 2)}}

    def c_retrieve(self, s: ChatState):
        t0 = time.time()
        q = s["standalone"]                                   # what the answering model is asked
        sq = self._search_query(q)                            # what the search engine is asked (legal terms)
        n = getattr(self.rr, "max_candidates", 20)          # 20 on the GPU reranker, 8 on the CPU fallback
        # 1) core provisions for the problem described (assault -> PPC 337A/352, CrPC 154 ...)
        topic = self._topic_hits(q)
        seen = {h["chunk_id"] for h in topic}
        # 2) statute/Constitution search, 3) everything (judgments too)
        law = [h for h in self.r.search(sq, k=3 if n < 12 else 6, doc_types={"statute", "constitution"}, per_doc=1)
               if h["chunk_id"] not in seen]
        seen |= {h["chunk_id"] for h in law}
        room = max(n - len(topic) - len(law), 3)
        cands = topic + law + [h for h in self.r.search(sq, k=n, per_doc=2) if h["chunk_id"] not in seen][:room]
        # rank by the user's own words + legal vocabulary; the model's rewrite only widens the search (it can drift,
        # e.g. "beaten for asking about my money" -> "unpaid wages")
        ranked = self.rr.rerank(expand(q), cands)
        top = self._select(ranked)
        best = ranked[0]["rerank"] if ranked else 0.0
        if topic:     # a recognised legal problem with its core law found is never "not covered"
            best = max(best, self.rr.answer_min)
        return {"hits": top, "best": best, "prompt": Retriever.render(top, q), "search": sq,
                "timings": {**s.get("timings", {}), "retrieve": round(time.time() - t0, 2)}}

    def _select(self, ranked):
        """The passages the model sees, law first (the model leans on the first sources):
        recognised problem -> its core provisions (best 3), then the best other law, then at most 2 judgments;
        otherwise the reranker's top k, with at least 2 statute/Constitution passages."""
        topic = [h for h in ranked if h.get("topic")]
        law = [h for h in ranked if h["doc_type"] != "judgment" and not h.get("topic")]
        judg = [h for h in ranked if h["doc_type"] == "judgment"]
        if topic:
            core = topic[:3]
            more_law = [h for h in law if h.get("rerank", 0) >= max(0.05, core[-1].get("rerank", 0))][:1]
            picked = core + more_law
            return picked + judg[:self.k - len(picked)]
        top = ranked[:self.k]
        need = 2 - sum(h["doc_type"] != "judgment" for h in top)
        if need > 0:
            extra = [h for h in law if h not in top][:need]
            top = top[:self.k - len(extra)] + extra
        return sorted(top, key=lambda h: (h["doc_type"] == "judgment", -h.get("rerank", 0)))

    def _topic_hits(self, text, limit=6):
        out = []
        for prov in topic_provisions(text)[:limit]:
            hit = self.judge_helper.law.find(prov)
            if hit:
                c = self.r.first_chunk(hit[2])
                if c:
                    c["topic"] = True
                    out.append(c)
        return out

    def _search_query(self, q):
        """Everyday words -> legal terms (always), plus a formal rewrite by the base model when it is online."""
        sq = expand(q)
        if not isinstance(self.llm, llm_mod.MockLLM):
            try:
                formal = self.llm.chat(SEARCH_SYSTEM, q, max_tokens=60, model=self.llm.base_model)
                formal = clean_formal(formal.strip().strip('"').split("\n")[0].strip())
                if formal and len(formal.split()) <= 40:
                    sq = expand(f"{q} {formal}")
            except llm_mod.LLMError:
                pass
        return sq

    def c_gate(self, s: ChatState):
        return {"refused": "check" if s.get("best", 0) < self.rr.answer_min else None}

    def c_guard(self, s: ChatState):
        kind = "not_covered"
        try:
            v = self.llm.chat(GUARD_SYSTEM, s["standalone"], max_tokens=3, model=self.llm.base_model)
            if "OTHER" in v.upper():
                kind = "off_topic"
        except llm_mod.LLMError:
            pass
        return {"refused": kind, "draft": OFF_TOPIC if kind == "off_topic" else NOT_COVERED, "abstained": True}

    def c_generate(self, s: ChatState):
        t0 = time.time()
        write = get_stream_writer()
        parts = []
        try:
            for piece in self.llm.stream(SYSTEM["citizen_advisory"], s["prompt"], max_tokens=600):
                parts.append(piece)
                write({"token": piece})
        except llm_mod.LLMError as e:
            return {"error": str(e)}
        return {"draft": "".join(parts).strip(), "timings": {**s.get("timings", {}), "generate": round(time.time() - t0, 2)}}

    def c_check(self, s: ChatState):
        warn = []
        ung = checks.ungrounded(s["draft"], s["prompt"])
        if ung:
            warn.append("The answer mentions " + ", ".join(map(checks.ref_label, ung)) +
                        ", which is not in the sources LegalMind retrieved. Check it before relying on it.")
        return {"warnings": warn, "abstained": checks.is_abstain(s["draft"])}

    def c_finalize(self, s: ChatState):
        answer = s.get("error") and f"The LegalMind model is not reachable right now ({s['error']})." or s.get("draft", "")
        return {"history": [{"q": s["question"], "a": answer}] if not s.get("error") else []}

    def chat_stream(self, session_id, question):
        """Yields ("token", text) while the answer is written, then ("result", payload)."""
        cfg = {"configurable": {"thread_id": session_id}}
        final = None
        for mode, data in self.chat_graph.stream({"question": question}, cfg, stream_mode=["custom", "values"]):
            if mode == "custom" and "token" in data:
                yield "token", data["token"]
            elif mode == "values":
                final = data
        s = final or {}
        answer = (f"The LegalMind model is not reachable right now. {s['error']}" if s.get("error")
                  else s.get("draft", ""))
        show_sources = not s.get("refused") and not s.get("error")
        yield "result", {
            "answer": answer, "question": question, "standalone_question": s.get("standalone", question),
            "refused": s.get("refused"), "abstained": s.get("abstained", False), "error": s.get("error"),
            "search_query": s.get("search", ""),
            "warnings": s.get("warnings", []), "best_score": s.get("best"),
            "sources": [_source_view(h, i) for i, h in enumerate(s.get("hits", []), 1)] if show_sources else [],
            "disclaimer": DISCLAIMER, "timings": s.get("timings", {}), "model": self.llm.name}

    def chat(self, session_id, question):
        for kind, data in self.chat_stream(session_id, question):
            if kind == "result":
                return data

    def reset(self, session_id):
        self.memory.delete_thread(session_id)

    # ================================================================ judge simulation
    def _build_judge(self):
        g = StateGraph(JudgeState)
        for n in ("validate", "gather", "generate", "check"):
            g.add_node(n, getattr(self, "j_" + n))
        g.set_entry_point("validate")
        g.add_conditional_edges("validate", lambda s: END if s.get("error") else "gather")
        g.add_edge("gather", "generate")
        g.add_conditional_edges("generate", lambda s: END if s.get("error") else "check")
        g.add_edge("check", END)
        return g.compile()

    def j_validate(self, s: JudgeState):
        facts = s["facts"]
        n = len(facts.split())
        # a personal question ("what should I do?") belongs in Legal Q&A, not in a simulated court ruling
        if n < 80 and re.search(r"\b(what (should|can|do) i|can i|should i|how (can|do) i|help me|what are my)\b",
                                facts, re.I):
            return {"error": "This looks like a question about your own situation. Ask it in the Legal Q&A tab: "
                             "it answers with the relevant law. Judge Simulation needs the facts of a case written "
                             "like a court file (who the parties are, what happened, what each side asks for)."}
        if n < 40:
            return {"error": "Please describe the case in more detail (at least a few sentences: who the parties "
                             "are, what happened, what is being asked of the court)."}
        warn = []
        if n < 80:
            warn.append(f"The facts are short ({n} words). Rulings are more reliable with 80-600 words of facts.")
        if n > 600:
            warn.append(f"The facts are long ({n} words); only the first part is used to find precedents.")
        return {"warnings": warn, "timings": {}}

    def j_gather(self, s: JudgeState):
        t0 = time.time()
        law = self.judge_helper.find_law(s["facts"])
        prec = self.judge_helper.find_precedents(s["facts"])
        return {"law": law, "precedents": prec, "prompt": JudgeHelper.prompt(s["facts"], prec, law),
                "timings": {"retrieve": round(time.time() - t0, 2)}}

    def j_generate(self, s: JudgeState):
        t0 = time.time()
        write = get_stream_writer()
        parts = []
        try:
            for piece in self.llm.stream(SYSTEM["judge_simulator"], s["prompt"], max_tokens=900):
                parts.append(piece)
                write({"token": piece})
            samples = []
            for _ in range(max(0, int(s.get("votes") or 1) - 1)):       # extra sampled rulings for the vote
                samples.append(self.llm.chat(SYSTEM["judge_simulator"], s["prompt"], max_tokens=900, temperature=0.7))
        except llm_mod.LLMError as e:
            return {"error": f"The LegalMind model is not reachable right now. {e}"}
        return {"draft": "".join(parts).strip(), "samples": samples,
                "timings": {**s.get("timings", {}), "generate": round(time.time() - t0, 2)}}

    def j_check(self, s: JudgeState):
        draft, warn = s["draft"], list(s.get("warnings", []))
        verdict = checks.parse_verdict(draft)
        if not checks.sections_ok(draft):
            warn.append("The simulated ruling is missing one of the five standard sections.")
        ung = checks.ungrounded(draft, s["prompt"])
        if ung:
            warn.append("The ruling cites " + ", ".join(map(checks.ref_label, ung)) +
                        ", which is not in the law or precedents provided. Check it before relying on it.")
        vote = None
        if s.get("samples"):
            all_v = [verdict] + [checks.parse_verdict(x) for x in s["samples"]]
            c = Counter(v for v in all_v if v not in ("NONE", "OTHER"))
            if c:
                top, n = c.most_common(1)[0]
                vote = {"verdict": top, "agreement": round(n / len(all_v), 2), "votes": dict(c), "n": len(all_v)}
        return {"warnings": warn, "result": {"verdict": verdict, "vote": vote, "sections": checks.split_sections(draft)}}

    def judge_stream(self, facts, votes=1):
        final = None
        for mode, data in self.judge_graph.stream({"facts": facts, "votes": votes}, stream_mode=["custom", "values"]):
            if mode == "custom" and "token" in data:
                yield "token", data["token"]
            elif mode == "values":
                final = data
        s = final or {}
        res = s.get("result", {})
        yield "result", {
            "error": s.get("error"), "warnings": s.get("warnings", []), "ruling": s.get("draft", ""),
            "sections": res.get("sections", {}), "verdict": res.get("verdict"), "vote": res.get("vote"),
            "precedents": s.get("precedents", []),
            "law": [{"header": x["header"], "text": x["text"], "how": x["how"], "doc_id": x["doc_id"]}
                    for x in s.get("law", [])],
            "disclaimer": JUDGE_DISCLAIMER, "timings": s.get("timings", {}), "model": self.llm.name}

    def judge(self, facts, votes=1):
        for kind, data in self.judge_stream(facts, votes):
            if kind == "result":
                return data

