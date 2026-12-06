"""Judge Simulator Agent (FE-4 / FR2.4): structured ruling from the facts and the retrieved sources.

With an LLM backend, the prompt uses the exact shape the team's LLaMA 3 8B is fine-tuned on
(system prompt + "SOURCES:\\n[1] Judgment ... " + question), so the model sees at run time what it
saw in training. Without a backend, a deterministic template builds the ruling from the
retrieved material, so the full pipeline works before the model is ready.
"""
from __future__ import annotations

import json
import re

from ..llm.backends import LLMBackend
from ..schemas import CaseInput, Outcome, OutcomePrediction, Precedent, Ruling, StatuteRef
from .citation_guard import Sources

# Same opening as the fine-tuning data's judicial_simulation system prompt (scripts/09_build_finetune_data.py)
SYSTEM_PROMPT = (
    "You are LegalMind's judicial reasoning assistant for Pakistani courts. Reason only from the SOURCES "
    "provided (judgments and law). State what the court decided and why, citing only material in the sources. "
    "If the sources do not answer the question, say so.\n\n"
    "Write a simulated ruling with exactly these five headed parts:\n"
    "FINDINGS OF FACT:\nAPPLICABLE LAW:\nLEGAL REASONING:\nVERDICT:\nREMEDY:\n"
    "Cite sources only by their number in square brackets, e.g. [1] or [6]. Do not name any case, citation, "
    "Act or section that is not in the SOURCES."
)

_HEADINGS = {
    "findings_of_fact": r"FINDINGS\s+OF\s+FACTS?",
    "applicable_law": r"APPLICABLE\s+LAWS?",
    "legal_reasoning": r"(?:LEGAL\s+)?REASONING",
    "verdict": r"VERDICT|DECISION",
    "remedy": r"REMEDY|RELIEF",
}

VERDICT_TEXT = {
    Outcome.ALLOWED: "The claim of the plaintiff/petitioner succeeds and is allowed.",
    Outcome.DISMISSED: "The claim of the plaintiff/petitioner fails and is dismissed.",
    Outcome.PARTLY_ALLOWED: "The claim is allowed in part.",
    Outcome.REMANDED: "The matter is remanded to the competent forum for decision afresh.",
    Outcome.UNKNOWN: "The sources do not allow a confident verdict on these facts.",
}


def _clip(text: str, words: int) -> str:
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def build_user_prompt(case: CaseInput, precedents: list[Precedent], statutes: list[StatuteRef],
                      prediction: OutcomePrediction | None, extra_instruction: str = "") -> str:
    lines = ["SOURCES:"]
    for i, p in enumerate(precedents, 1):
        year = f", {p.year}" if p.year else ""
        lines.append(f"[{i}] Judgment {p.doc_id} ({p.court}{year}) {p.case_name}, {p.citation}. "
                     f"Outcome: {p.verdict_raw or p.outcome.value}.\nKey holding: {p.key_holding}\n"
                     f"{_clip(p.excerpt, 260)}")
    off = len(precedents)
    for i, s in enumerate(statutes, 1):
        lines.append(f"[{off + i}] {s.label}:\n{_clip(s.text, 160)}")

    q = [f"\nQUESTION: Acting as the judge, decide the following case using only the SOURCES."]
    if case.plaintiff or case.respondent:
        q.append(f"Parties: {case.plaintiff or 'Plaintiff'} (plaintiff/petitioner) v. "
                 f"{case.respondent or 'Respondent'} (respondent/defendant).")
    if case.legal_area:
        q.append(f"Legal area: {case.legal_area}.")
    if case.jurisdiction:
        q.append(f"Jurisdiction: {case.jurisdiction}.")
    q.append(f"Facts: {case.facts}")
    if prediction and prediction.label != Outcome.UNKNOWN:
        q.append(f"(An outcome model estimates '{prediction.label.value}' with confidence "
                 f"{prediction.confidence:.0%}; follow the sources if they point elsewhere.)")
    if extra_instruction:
        q.append(extra_instruction)
    return "\n".join(lines) + "\n" + " ".join(q)


def parse_ruling(raw: str) -> Ruling | None:
    raw = raw.strip()
    # JSON first (some backends may return it)
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if all(k in d for k in ("findings_of_fact", "verdict")):
                return Ruling(**{k: str(d.get(k, "")) for k in _HEADINGS})
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    heads = "|".join(f"(?P<{k}>{p})" for k, p in _HEADINGS.items())
    pat = re.compile(rf"^\s*(?:\*\*|#+\s*)?(?:{heads})\s*(?:\*\*)?\s*:?\s*(?:\*\*)?", re.I | re.M)
    marks = [(m.lastgroup, m.start(), m.end()) for m in pat.finditer(raw)]
    if len(marks) < 3:
        return None
    out = {k: "" for k in _HEADINGS}
    for idx, (key, _, end) in enumerate(marks):
        stop = marks[idx + 1][1] if idx + 1 < len(marks) else len(raw)
        if not out[key]:
            out[key] = raw[end:stop].strip()
    if not out["verdict"]:
        return None
    return Ruling(**out)


_AMOUNT_RE = re.compile(r"(?:PKR|Rs\.?|Rupees)\s*([\d,]+(?:\.\d+)?(?:\s*(?:million|lac|lakh|crore))?)", re.I)


def template_ruling(case: CaseInput, precedents: list[Precedent], statutes: list[StatuteRef],
                    prediction: OutcomePrediction) -> Ruling:
    """Deterministic, fully grounded ruling used when no LLM is configured."""
    plaintiff = (case.plaintiff or "the plaintiff/petitioner").rstrip(".")
    respondent = (case.respondent or "the respondent").rstrip(".")
    findings = (f"The case is between {plaintiff} and {respondent}. On the facts placed before the court: "
                f"{case.facts.strip()}")

    off = len(precedents)
    if statutes:
        law = "\n".join(f"[{off + i}]: {_clip(s.text, 45)}" for i, s in enumerate(statutes, 1))
    else:
        law = "No statutory provision was retrieved for these facts; the matter is decided on the precedents below."

    reasoning = []
    for i, p in enumerate(precedents, 1):
        yr = f" ({p.year})" if p.year else ""
        reasoning.append(f"In [{i}], the {p.court}{yr} ({p.verdict_raw or p.outcome.value}) observed: "
                         f"\"{p.key_holding.strip()}\"")
    label = prediction.label
    same = [i for i, p in enumerate(precedents, 1) if p.outcome == label]
    if same and label != Outcome.UNKNOWN:
        refs = ", ".join(f"[{i}]" for i in same)
        reasoning.append(f"The closest precedents ({refs}) ended in the same result, and applying their reasoning "
                         f"to the facts above leads this court to the same conclusion.")
    if prediction.confidence and prediction.confidence < 0.5:
        reasoning.append("The precedents are divided, so this outcome is uncertain.")

    amounts = _AMOUNT_RE.findall(case.facts)
    if label == Outcome.ALLOWED:
        remedy = (f"{respondent} shall pay {plaintiff} PKR {amounts[0]}" if amounts
                  else f"The relief sought by {plaintiff} is granted")
        remedy += ", together with costs of the proceedings."
    elif label == Outcome.PARTLY_ALLOWED:
        remedy = "Relief is granted to the extent established on the record; the remaining claims are declined. Parties to bear their own costs."
    elif label == Outcome.REMANDED:
        remedy = "The impugned order is set aside and the matter is sent back for a fresh decision after hearing both parties."
    elif label == Outcome.DISMISSED:
        remedy = f"No relief is granted to {plaintiff}. Parties to bear their own costs."
    else:
        remedy = "No remedy can be stated from the retrieved sources."

    return Ruling(findings_of_fact=findings, applicable_law=law, legal_reasoning="\n\n".join(reasoning),
                  verdict=VERDICT_TEXT[label], remedy=remedy, generated_by="template")


class JudgeSimulatorAgent:
    def __init__(self, llm: LLMBackend | None = None, max_tokens: int = 1400):
        self.llm = llm
        self.max_tokens = max_tokens

    @property
    def backend_name(self) -> str:
        return self.llm.name if self.llm else "template"

    def run(self, case: CaseInput, src: Sources, prediction: OutcomePrediction,
            violations: list[str] | None = None) -> Ruling:
        if self.llm is None:
            return template_ruling(case, src.precedents, src.statutes, prediction)
        extra = ""
        if violations:
            extra = ("Your previous answer cited material that is not in the SOURCES: "
                     + "; ".join(violations[:10]) + ". Rewrite the ruling citing only [1]-[" + str(src.n) + "].")
        prompt = build_user_prompt(case, src.precedents, src.statutes, prediction, extra)
        raw = self.llm.complete(SYSTEM_PROMPT, prompt, max_tokens=self.max_tokens, temperature=0.2)
        ruling = parse_ruling(raw)
        if ruling is None:
            # Unparseable output: keep the model's text as reasoning rather than inventing structure.
            ruling = template_ruling(case, src.precedents, src.statutes, prediction)
            ruling.legal_reasoning = raw.strip() or ruling.legal_reasoning
            ruling.generated_by = f"{self.backend_name} (unstructured, template fallback for other parts)"
        else:
            ruling.generated_by = self.backend_name
        return ruling
