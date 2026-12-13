"""Run the LegalMind application's judge simulation behind this UI.

The original LegalMind app (application/legalmind_rag) is what the fine-tuned Llama 3 8B was built and evaluated
with. This bridge uses it for retrieval and generation, and converts the result into this module's schemas so the
presentation UI, history and PDF export work unchanged:

* law       : provisions named in the facts, the core-law topic map and a reranked statute/Constitution search
              (JudgeHelper.find_law)
* precedents: reranked judgment search with the Qwen-extracted precedent cards (JudgeHelper.find_precedents)
* prompt    : exactly the training format: CASE FACTS / PRECEDENTS (retrieved) / RELEVANT LAW / "Write the ruling."
              with the training system prompt `judge_simulator`
* output    : the five trained sections and one of the 9 trained verdict labels
* checks    : citation audit (sections/Articles not in the supplied law or precedents), all five sections present;
              one regeneration if either fails, then the leftover unsupported references are reported

Enable it with `serve_presentation.py --legalmind-format`.
"""
from __future__ import annotations

import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from .llm.backends import LLMError
from .schemas import (CaseInput, CitationAudit, OutcomePrediction, Outcome, Precedent, Ruling, SimulationResult,
                      StatuteRef)

APP = Path(__file__).resolve().parents[2] / "application"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from legalmind_rag import checks  # noqa: E402
from legalmind_rag import llm as lm_llm  # noqa: E402
from legalmind_rag.judge import JudgeHelper  # noqa: E402
from legalmind_rag.prompts import SYSTEM  # noqa: E402
from legalmind_rag.reranker import AutoReranker  # noqa: E402
from legalmind_rag.retriever import Retriever  # noqa: E402

# the 9 trained verdict labels -> this module's coarse outcome classes
_OUTCOME = {
    "Petition Accepted": Outcome.ALLOWED, "Appeal Allowed": Outcome.ALLOWED, "Acquitted": Outcome.ALLOWED,
    "Petition Dismissed": Outcome.DISMISSED, "Appeal Dismissed": Outcome.DISMISSED, "Convicted": Outcome.DISMISSED,
    "Order Modified": Outcome.PARTLY_ALLOWED, "Disposed With Directions": Outcome.PARTLY_ALLOWED,
    "Case Remanded": Outcome.REMANDED,
}


def _outcome(verdict: str) -> Outcome:
    return _OUTCOME.get(checks.parse_verdict(f"Verdict: {verdict}"), Outcome.UNKNOWN)


# ---------------------------------------------------------------- checks on a draft ruling
_ABBR = {"ppc": "pakistan penal code", "crpc": "criminal procedure", "cr.p.c": "criminal procedure",
         "cpc": "civil procedure", "c.p.c": "civil procedure", "qso": "qanun shahadat", "mflo": "muslim family laws",
         "dmma": "dissolution muslim marriages"}
_GENERIC = set("the of and act ordinance code pakistan west order rules regulation regulations its this that "
               "said under section sections article articles".split())
# "Section 12 of the Punjab Rented Premises Act 2009", "Section 489F, Pakistan Penal Code", "s.497 Cr.P.C."
_CITE = re.compile(r"\b(?:sections?|ss?\.|articles?|art\.)\s*(\d+[a-z]?(?:-[a-z])?)(?:\(\w+\))*\s*(?:,|of)?\s*"
                   r"((?:the[ \t]+)?(?:[A-Z][\w'.\-&]*|PPC|CrPC|CPC)(?:[ \t]+(?:[A-Z][\w'.\-&()]*|of|and|\d{4}))*)?",
                   re.IGNORECASE)
_PLACES = {"punjab", "sindh", "islamabad", "karachi", "lahore", "khyber", "pakhtunkhwa", "balochistan", "cantonments",
           "federal", "capital"}
_LAW_WORD = re.compile(r"\b(act|ordinance|code|constitution|order|rules|ppc|crpc|cpc|cr\.p\.c|qso|mflo|dmma)\b", re.I)


def _act_tokens(name: str) -> set[str]:
    low = name.lower()
    for ab, full in _ABBR.items():
        if re.search(rf"(?<![\w.]){re.escape(ab)}(?!\w)", low):
            low += " " + full
    return {w for w in re.findall(r"[a-z]+", low) if w not in _GENERIC and len(w) > 2}


def _citations(text: str) -> list[tuple[str, set[str], str]]:
    """(number key, Act-name tokens, original text) for every 'Section N <Act>' style citation that names a law."""
    out = []
    for m in _CITE.finditer(text):
        act = (m.group(2) or "").strip()
        if not act or not _LAW_WORD.search(act):
            continue
        out.append((re.sub(r"[\s\-.]", "", m.group(1)).upper(), _act_tokens(act), m.group(0).strip(" ,.;")))
    return out


def _act_mismatches(draft: str, prompt: str) -> list[str]:
    """Citations whose section number was supplied, but for a different Act (e.g. 'Section 12, Punjab Rented
    Premises Act' when only 'Section 12, Shops and Establishments Ordinance' was given)."""
    supplied = _citations(prompt)
    bad = []
    for num, toks, raw in _citations(draft):
        if not toks:
            continue
        same_num = [t for n, t, _ in supplied if n == num]
        if not same_num:
            continue  # unknown number: the ungrounded check already reports it
        place = toks & _PLACES          # a named province/city must match too ("Punjab" vs "Islamabad" Rent Ordinance)
        if not any(len(toks & t) >= min(2, len(toks), len(t)) and place <= t for t in same_num if t):
            bad.append(raw)
    return list(dict.fromkeys(bad))


def _remedy_outcome(remedy: str) -> Outcome | None:
    """Coarse outcome the remedy text describes, or None when it is unclear or mixed."""
    r = remedy.lower()
    if re.search(r"remand|sent back|remitted|fresh decision|decide afresh", r):
        return Outcome.REMANDED
    win = bool(re.search(r"acquit|bail\b[^.]*\b(?:granted|admitted|allowed)|admitted\b[^.]*\bbail|(?:appeal|petition|suit|"
                         r"revision|application|writ)\b[^.]*\b(?:allowed|accepted|decreed|granted)|reinstat|"
                         r"set aside the (?:impugned|eviction|dismissal|conviction)|decree (?:is|was) passed|"
                         r"marriage (?:is|stands) dissolved", r))
    lose = bool(re.search(r"(?:appeal|petition|suit|revision|application|writ)\b[^.]*\b(?:dismissed|rejected)|"
                          r"dismissed the [\w' ]*(?:appeal|petition|suit|revision)|conviction (?:is|was) (?:upheld|"
                          r"maintained)|upheld the (?:eviction|conviction|order|judgment)|(?:eviction|conviction) "
                          r"(?:order )?(?:is|was) upheld", r))
    if win == lose:
        return None
    return Outcome.ALLOWED if win else Outcome.DISMISSED


_COURTS = re.compile(r"\b(?:the\s+)?(?:(?:Lahore|Sindh|Islamabad|Peshawar|Balochistan)\s+High\s+Court|"
                     r"Supreme\s+Court(?:\s+of\s+Pakistan)?|Federal\s+Shariat\s+Court)\b", re.IGNORECASE)


def _drop_unstated_courts(text: str, facts: str) -> tuple[str, list[str]]:
    """Replace a named court the facts never mention ('The Lahore High Court found') with 'the court'."""
    removed = []

    def sub(m):
        name = re.sub(r"^the\s+", "", m.group(0), flags=re.I)
        if name.lower() in facts.lower():
            return m.group(0)
        removed.append(name)
        return "the court"

    out = _COURTS.sub(sub, text)
    out = re.sub(r"(^|\n|[.!?:]\s+)the court", lambda m: m.group(1) + "The court", out)
    return out, removed


def _ref(header: str):
    """'Section 37, Contract Act 1872' -> 's37'; 'Article 10A, Constitution...' -> 'a10a'."""
    r = checks.refs(header)
    return next(iter(r)) if r else None


class _JudgeInfo:
    """What the API and launcher read from `pipeline.judge`."""

    def __init__(self, name):
        self.backend_name = name
        self.llm = True
        self.grounded_rulings = False
        self.precedent_words = self.statute_words = 0
        self.max_tokens = 900


class LegalMindPipeline:
    """Drop-in for JudgeSimulationPipeline (run / search_precedents / health attributes)."""

    def __init__(self, base, base_url: str, api_key: str, model: str = "legalmind", max_regenerations: int = 2,
                 retriever=None):
        # keep the original index/predictor objects for the health endpoint
        self.index, self.statute_index, self.predictor = base.index, base.statute_index, base.predictor
        self.llm = lm_llm.OpenAICompatLLM(base_url, api_key, model=model)
        self.retriever = retriever or Retriever()   # shared with the Legal Q&A agent when serve_presentation passes it
        self.helper = JudgeHelper(self.retriever, AutoReranker(self.llm))
        self.max_regenerations = max_regenerations
        # the UI allows a 240 s request timeout for names starting with "openai-compatible:"
        self.judge = _JudgeInfo(f"openai-compatible:{model} · LegalMind format (fine-tuned Llama 3 8B)")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _facts(case: CaseInput) -> str:
        facts = case.facts.strip()
        parties = []
        if case.plaintiff:
            parties.append(f"The plaintiff/petitioner is {case.plaintiff.strip().rstrip('.')}.")
        if case.respondent:
            parties.append(f"The respondent is {case.respondent.strip().rstrip('.')}.")
        return " ".join(parties + [facts])

    @staticmethod
    def _precedent(p: dict) -> Precedent:
        return Precedent(
            doc_id=p["doc_id"], case_name=p.get("title") or p["doc_id"], year=p.get("year"),
            court=str(p.get("court") or ""), citation=p["doc_id"], key_holding=p.get("held") or "",
            excerpt=p.get("held") or "", outcome=_outcome(p.get("verdict") or ""), verdict_raw=p.get("verdict") or "",
            score=float(p.get("score") or 0.0), source_url=p.get("source_url") or "")

    def _prediction(self, precedents: list[dict]) -> OutcomePrediction:
        votes = Counter(_outcome(p.get("verdict") or "").value for p in precedents)
        votes.pop(Outcome.UNKNOWN.value, None)
        classes = [o.value for o in Outcome if o is not Outcome.UNKNOWN]
        total = sum(votes.values())
        if not total:
            return OutcomePrediction(label=Outcome.UNKNOWN, confidence=0.0, probabilities={c: 0.0 for c in classes},
                                     method="precedent-vote", explanation="No retrieved precedent has a known verdict.")
        label, n = votes.most_common(1)[0]
        return OutcomePrediction(label=Outcome(label), confidence=round(n / total, 2),
                                 probabilities={c: round(votes.get(c, 0) / total, 3) for c in classes},
                                 method="precedent-vote",
                                 explanation=f"{n} of {total} retrieved precedents ended '{label}'.")

    def _issues(self, draft: str, prompt: str) -> list[str]:
        """Problems that make a draft unreliable; an empty list means it passed every check."""
        out = [f"{checks.ref_label(r)} (not in the supplied law or precedents)" for r in checks.ungrounded(draft, prompt)]
        out += [f"{c} (this section of that Act was not supplied)" for c in _act_mismatches(draft, prompt)]
        if not checks.sections_ok(draft):
            out.append("One of the five ruling sections is missing")
        sec = checks.split_sections(draft)
        label = checks.parse_verdict(draft)
        said, meant = _OUTCOME.get(label), _remedy_outcome(sec.get("Remedy", ""))
        if said and meant and said != meant:
            out.append(f"Verdict '{label}' contradicts the remedy ('{sec.get('Remedy', '')[:90]}')")
        return out

    def _generate(self, prompt: str) -> tuple[str, list, int]:
        """Up to 1 + max_regenerations drafts; returns the first clean one, else the one with the fewest issues."""
        best, regenerations = None, 0
        for attempt in range(self.max_regenerations + 1):
            try:
                draft = self.llm.chat(SYSTEM["judge_simulator"], prompt, max_tokens=900,
                                      temperature=0.0 if attempt == 0 else 0.4)
            except lm_llm.LLMError as e:
                raise LLMError(f"The LegalMind model is not reachable: {e}") from e
            issues = self._issues(draft, prompt)
            if best is None or len(issues) < len(best[1]):
                best = (draft, issues)
            if not issues:
                break
            regenerations = attempt + 1 if attempt < self.max_regenerations else regenerations
        return best[0], best[1], regenerations

    # ------------------------------------------------------------------ API
    def search_precedents(self, case: CaseInput) -> list[Precedent]:
        return [self._precedent(p) for p in self.helper.find_precedents(self._facts(case), k=case.top_k)]

    def run(self, case: CaseInput, simulation_id: str | None = None) -> SimulationResult:
        sid = simulation_id or uuid.uuid4().hex
        facts = self._facts(case)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        law = self.helper.find_law(facts)
        timings["retrieve_statutes"] = round((time.perf_counter() - t0) * 1000, 1)
        t0 = time.perf_counter()
        precedents = self.helper.find_precedents(facts, k=case.top_k)
        timings["retrieve_precedents"] = round((time.perf_counter() - t0) * 1000, 1)

        prompt = JudgeHelper.prompt(facts, precedents, law)
        t0 = time.perf_counter()
        draft, issues, regenerations = self._generate(prompt)
        timings["simulate_ruling"] = round((time.perf_counter() - t0) * 1000, 1)

        draft, courts = _drop_unstated_courts(draft, facts)
        sec = checks.split_sections(draft)
        if len(sec) < 3:
            raise LLMError("The model did not return a structured ruling. Try again or add more detail to the facts.")
        verdict_label = checks.parse_verdict(draft)
        verdict_text = sec.get("Verdict", "")
        if verdict_label not in ("NONE", "OTHER") and verdict_label.lower() not in verdict_text.lower():
            verdict_text = f"{verdict_label}. {verdict_text}".strip()

        cited = checks.refs(draft)
        statutes = [StatuteRef(section_id=x["doc_id"], label=x["header"], text=x["text"][:1500]) for x in law]
        cited_statutes = [x["doc_id"] for x in law if _ref(x["header"]) in cited]
        cited_precedents = [p["doc_id"] for n, p in enumerate(precedents, 1)
                            if f"[P{n}]" in draft or p["doc_id"] in draft]

        ruling = Ruling(
            findings_of_fact=sec.get("Findings of fact", ""),
            applicable_law=sec.get("Applicable law", ""),
            legal_reasoning=sec.get("Reasoning", ""),
            verdict=verdict_text or verdict_label,
            remedy=sec.get("Remedy", ""),
            cited_precedents=cited_precedents, cited_statutes=cited_statutes,
            generated_by=self.judge.backend_name,
        )
        allowed = [x["header"] for x in law] + [
            f"[P{n}] {p.get('title') or p['doc_id']} ({p.get('court')}, {p.get('year')})"
            for n, p in enumerate(precedents, 1)]
        # what still needs review after the regenerations, plus courts replaced because the facts never named them
        notes = issues + [f"{c} (court not named in the facts; replaced with 'the court')"
                          for c in dict.fromkeys(courts)]
        audit = CitationAudit(
            passed=not issues, allowed_citations=allowed,
            found_citations=sorted(checks.ref_label(r) for r in cited) + [f"[P{n}]" for n in range(1, len(precedents) + 1)
                                                                          if f"[P{n}]" in draft],
            removed_citations=notes,
            regenerations=regenerations)
        timings["total"] = round(sum(timings.values()), 1)
        return SimulationResult(
            simulation_id=sid, case=case, precedents=[self._precedent(p) for p in precedents], statutes=statutes,
            prediction=self._prediction(precedents), ruling=ruling, citation_audit=audit,
            llm_backend=self.judge.backend_name, timings_ms=timings)
