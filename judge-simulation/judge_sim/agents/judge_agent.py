"""Judge Simulator Agent (FE-4 / FR2.4): structured ruling from the facts and the retrieved sources.

With an LLM backend, the prompt uses the exact shape the team's LLaMA 3 8B is fine-tuned on
(system prompt + "SOURCES:\\n[1] Judgment ... " + question), so the model sees at run time what it
saw in training. Without a backend, a deterministic template builds the ruling from the
retrieved material, so the full pipeline works before the model is ready.
"""
from __future__ import annotations

import json
import re

from ..llm.backends import LLMBackend, LLMError, OpenAICompatLLM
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

GROUNDED_PROMPT = (
    "You are deciding the claimant's actual request in a fictional Pakistani legal simulation. "
    "Use only CASE FACTS and STATUTORY EXCERPTS. Identify what relief is requested and apply the exact "
    "statutory rule and any applicable exception to that request. A rule permitting the challenged action "
    "defeats a claim based solely on that action being prohibited. Do not add a notice, hearing, inquiry, "
    "or other procedural requirement unless the cited excerpt states it and its conditions are met. "
    "Do not invent claims, defences, payments, or case history. Treat unstated facts as unknown.\n\n"
    "The verdict describes the disposition of the claimant's requested relief. "
    "Allowed means all requested relief succeeds, including a single supported request. "
    "Dismissed means every request fails, including a single request defeated by the applicable rule. "
    "Partly allowed requires an identifiable part of the requested relief to succeed and another part to fail. "
    "When you choose Partly allowed, name both parts in the reasoning. A generic limit on remedies is not a partial denial. "
    "Use Remanded only when the cited rule supports returning the matter for a new decision. "
    "Use Insufficient evidence when no rule applies or a missing material fact prevents a decision.\n\n"
    "Return one JSON object in this order: findings_of_fact, applicable_law, legal_reasoning, verdict, remedy. "
    "Copy CASE FACTS verbatim in findings_of_fact. In applicable_law, list up to two source numbers for "
    "directly applicable rules, or [] if none apply. In legal_reasoning, write one short sentence linking "
    "the decisive fact and rule to why the requested relief succeeds or fails, with a citation as [number]. "
    "Explain the simulation in the present tense. Use the permitted qualitative remedy for the verdict."
)

_GROUNDED_REMEDIES = {
    "Allowed": "Any recovery is limited to the relief supported by the supplied facts and law.",
    "Dismissed": "No relief is granted in the simulation.",
    "Partly allowed": "Any recovery is limited to the part of the claim supported by the supplied facts and law.",
    "Remanded": "The unresolved issues must be considered afresh.",
    "Insufficient evidence": "No remedy can be determined from the supplied facts and law.",
}

_STATUTE_READING_NOTES = {
    "CivilServantsAct1973-s11": (
        "Section 11(1)(i) permits termination without notice during initial probation. "
        "A first appointment by direct recruitment falls outside the former-post lien proviso for promotion or transfer. "
        "When that proviso does not apply, a challenge based solely on missing prior notice fails under this rule. "
        "Address only the claim and relief actually requested."
    ),
}

_SALE_TERMS = re.compile(r"\b(?:ownership|title|property in the goods|payable on|payment (?:was |is )?due on)\b", re.I)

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
                      prediction: OutcomePrediction | None, extra_instruction: str = "",
                      precedent_words: int = 260, statute_words: int = 160) -> str:
    lines = ["SOURCES:"]
    for i, p in enumerate(precedents, 1):
        year = f", {p.year}" if p.year else ""
        lines.append(f"[{i}] Judgment {p.doc_id} ({p.court}{year}) {p.case_name}, {p.citation}. "
                     f"Outcome: {p.verdict_raw or p.outcome.value}.\nKey holding: {p.key_holding}\n"
                     f"{_clip(p.excerpt, precedent_words)}")
    off = len(precedents)
    for i, s in enumerate(statutes, 1):
        lines.append(f"[{off + i}] {s.label}:\n{_clip(s.text, statute_words)}")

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
        self.precedent_words = 260
        self.statute_words = 160
        self.grounded_rulings = False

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
        if self.grounded_rulings and isinstance(self.llm, OpenAICompatLLM):
            return self._run_grounded(case, src, extra)
        prompt = build_user_prompt(
            case, src.precedents, src.statutes, prediction, extra, self.precedent_words, self.statute_words,
        )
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

    def _run_grounded(self, case: CaseInput, src: Sources, correction: str) -> Ruling:
        facts = case.facts.strip()
        statute_ids = list(range(len(src.precedents) + 1, src.n + 1))
        law = {
            "type": "array",
            "maxItems": min(2, len(statute_ids)),
            "items": {"enum": statute_ids} if statute_ids else {"type": "integer"},
        }
        insufficient_verdict = "Insufficient evidence"
        insufficient_reasoning = (
            "The supplied facts and retrieved law do not establish how the claim should be decided."
            if statute_ids else
            "No applicable statute was retrieved to resolve the claim on the supplied facts."
        )
        fields = {
            "findings_of_fact": {"const": facts},
            "applicable_law": law,
            "legal_reasoning": {"const": insufficient_reasoning},
            "verdict": {"const": insufficient_verdict},
            "remedy": {"const": _GROUNDED_REMEDIES[insufficient_verdict]},
        }
        insufficient = {
            "type": "object",
            "additionalProperties": False,
            "required": list(_HEADINGS),
            "properties": fields,
        }
        schema = insufficient
        if statute_ids:
            supported = [
                {
                    **insufficient,
                    "properties": {
                        **fields,
                        "applicable_law": {**law, "minItems": 1},
                        "legal_reasoning": {"type": "string", "minLength": 1, "maxLength": 260},
                        "verdict": {"const": verdict},
                        "remedy": {"const": remedy},
                    },
                }
                for verdict, remedy in _GROUNDED_REMEDIES.items()
                if verdict != insufficient_verdict
            ]
            schema = {"anyOf": [insufficient, *supported]}
        excerpts = "\n".join(
            f"[{number}] {section.label}: {_clip(section.text, 200)}"
            for number, section in zip(statute_ids, src.statutes, strict=True)
        )
        reading_notes = "".join(
            f"Reading guide for [{number}]: {note}\n\n"
            for number, section in zip(statute_ids, src.statutes, strict=True)
            if (note := _STATUTE_READING_NOTES.get(section.section_id))
        )
        prompt = (
            f"CASE FACTS:\n{facts}\n\nLegal area: {case.legal_area}\nJurisdiction: {case.jurisdiction}"
            f"\n\nSTATUTORY EXCERPTS:\n{excerpts or 'None retrieved.'}\n\n"
            "Decide the relief actually requested. Check that the verdict follows from the cited rule "
            f"and the reasoning identifies any denied part before selecting Partly allowed. {correction}"
        )
        if reading_notes:
            prompt += f"\n\n{reading_notes}"
        raw = self.llm.complete_structured(GROUNDED_PROMPT, prompt, schema, self.max_tokens)
        try:
            data = json.loads(raw)
            if data["findings_of_fact"] != facts or any(
                not data[key].strip() for key in ("legal_reasoning", "verdict", "remedy")
            ):
                raise ValueError("Incomplete or changed ruling")
            numbers = data["applicable_law"]
            if not isinstance(numbers, list) or len(numbers) > 2 or any(
                type(number) is not int or number not in statute_ids for number in numbers
            ):
                raise ValueError("Invalid source numbers")
            if not numbers and data["verdict"] != insufficient_verdict:
                raise ValueError("A definite verdict requires an applicable source")
            if data["remedy"] != _GROUNDED_REMEDIES.get(data["verdict"]):
                raise LLMError("Llama proposed remedy wording outside the permitted relief for this verdict.")
            if data["verdict"] == insufficient_verdict and data["legal_reasoning"] != insufficient_reasoning:
                raise LLMError("Llama returned reasoning inconsistent with an insufficient evidence verdict.")
            price_section = next((
                number for number, section in zip(statute_ids, src.statutes, strict=True)
                if number in numbers and section.label.startswith("Section 55, Sale of Goods Act 1930 (")
            ), None)
            if price_section is not None and not _SALE_TERMS.search(facts):
                data["legal_reasoning"] = (
                    f"The supplied facts do not establish whether ownership passed or payment fell due "
                    f"on a fixed date regardless of delivery [{price_section}]."
                )
                data["verdict"] = insufficient_verdict
                data["remedy"] = _GROUNDED_REMEDIES[insufficient_verdict]
            law = [f"[{number}]" for number in dict.fromkeys(numbers)]
            data["applicable_law"] = ", ".join(law) if law else "No applicable source was identified."
            return Ruling(**data, generated_by=self.backend_name)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise LLMError("Llama returned an incomplete ruling or changed the supplied facts.") from exc
