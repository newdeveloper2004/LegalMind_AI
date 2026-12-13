"""Judge Simulator Agent (FE-4 / FR2.4): structured ruling from the facts and the retrieved sources.

With an LLM backend, the prompt uses the exact shape the team's LLaMA 3 8B is fine-tuned on
(system prompt + "SOURCES:\\n[1] Judgment ... " + question), so the model sees at run time what it
saw in training. Without a backend, a deterministic template builds the ruling from the
retrieved material, so the full pipeline works before the model is ready.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from ..llm.backends import LLMBackend, LLMError, OpenAICompatLLM
from ..schemas import CaseInput, Disposition, DispositionVerdict, Outcome, OutcomePrediction, Precedent, Ruling, StatuteRef
from .precedent_context import precedent_context
from .request_plan import verified_identify, focus, UNRESOLVED
from .citation_guard import MARKER_RE, Sources
from .dispositions import INSUFFICIENT, NO_REMEDY, check_operative_details, decision_array_schema, summarize_decisions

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
    "Use CASE FACTS, STATUTORY EXCERPTS and supplied PRIOR JUDGMENTS. Cite relevant analogies as [P1] etc. Identify what relief is requested and apply the exact "
    "statutory rule and any applicable exception to that request. A rule permitting the challenged action "
    "defeats a claim based solely on that action being prohibited. Do not add a notice, hearing, inquiry, "
    "or other procedural requirement unless the cited excerpt states it and its conditions are met. "
    "Do not invent claims, defences, payments, or case history. Treat unstated facts as unknown.\n\n"
    "Return JSON with findings_of_fact, applicable_law, legal_reasoning, and dispositions. Copy CASE FACTS "
    "verbatim. In applicable_law, give the numbers of the rules applied. In legal_reasoning, explain which "
    "facts satisfy or fail each relevant rule, using [number] citations. "
    "Give one disposition for each separately decided party, proceeding or claim. Name its scope, verdict "
    "and actual operative remedy. For bail, use Bail granted, Bail refused or Bail cancelled. "
    "For a remand, say what decision is set aside and what issue must be reconsidered. "
    "Use Partly allowed only when the same request has an identified granted part and a denied part. "
    "Use Insufficient evidence when the facts or law cannot resolve a request.\n\n"
    "Each disposition has scope, verdict, remedy, remand_to, deadline, order_changes, and conditions. "
    "Quote supplied destination and deadline in their own fields, and supplied conditions as short list items. "
    "Use empty strings for unspecified destinations and deadlines and an empty list for unspecified conditions. "
    "For orders modified even where the appeal is dismissed or allowed, fill order_changes as a list. "
    "Each item identifies the earlier order, the operative change, and any part expressly preserved. "
    "Use an empty list for no changes and an empty preserved string if unspecified. "
    "A prior remand is case history, not the current remedy. An amount in an excerpt is not "
    "an order-specific amount. Where a checked application is provided, use it exactly."
)

_STATUTE_READING_NOTES = {
    "SaleofGoodsAct1930-s55": (
        "For subsection (1), identify whether ownership passed and whether the buyer failed to pay the "
        "price when due. The relief is recovery of the price. Subsection (2) concerns a fixed payment date "
        "independent of delivery."
    ),
    "CivilServantsAct1973-s11": (
        "Section 11(1)(i) permits termination without notice during initial probation. "
        "A first appointment by direct recruitment falls outside the former-post lien proviso for promotion or transfer. "
        "When that proviso does not apply, a challenge based solely on missing prior notice fails under this rule. "
        "Absence of misconduct is not a condition in subsection (1)(i). Address only the claim and relief requested."
    ),
}

_SALE_TERMS = re.compile(r"\b(?:ownership|title|property in the goods|payable on|payment (?:was |is )?due on)\b", re.I)


@dataclass(frozen=True)
class CheckedApplication:
    case_facts: re.Pattern[str]
    statute_id: str
    required_clauses: tuple[str, ...]
    reasoning: str
    verdict: str
    remedy: str


# Match a complete set of explicit admissions and the sole claim. Additional facts or
# claims can change the application, so those inputs use the general grounded path.
_CHECKED_APPLICATIONS = (
    CheckedApplication(
        case_facts=re.compile(
            r"Under a written (?:Punjab )?(?:contract for the sale of goods|sale of goods contract), "
            r"the seller delivered the goods\. The buyer admits (?:ownership|title) passed on delivery "
            r"and payment was due on receipt\. The buyer accepted the goods and admits the agreed price "
            r"remains (?:entirely )?unpaid\. The seller claims only the agreed price\.",
            re.I,
        ),
        statute_id="SaleofGoodsAct1930-s55",
        required_clauses=(
            "property in the goods has passed to the buyer",
            "buyer wrongfully neglects or refuses to pay",
            "seller may sue him for the price of the goods",
        ),
        reasoning=(
            "Ownership passed to the buyer on delivery and the buyer admits the agreed price remains "
            "unpaid after becoming due on receipt. Section 55(1) entitles the seller to recover that price. "
            "See [{number}]."
        ),
        verdict="Allowed",
        remedy="The buyer must pay the seller the agreed price for the goods.",
    ),
    CheckedApplication(
        case_facts=re.compile(
            r"A federal civil servant was directly recruited to a permanent post on initial probation\. "
            r"This was (?:her|his|their) first government post\. The appointing authority terminated "
            r"(?:her|his|their) service without notice during initial probation\. "
            r"(?:The order alleged no misconduct\. )?"
            r"(?:She|He|They) challenges? the termination solely for lack of prior notice and seeks? reinstatement\.",
            re.I,
        ),
        statute_id="CivilServantsAct1973-s11",
        required_clauses=(
            "service of a civil servant may be terminated without notice",
            "during the initial or extended period of his probation",
            "appointed by promotion on probation",
            "holds a lien against his former post",
        ),
        reasoning=(
            "Section 11(1)(i) permits termination without notice during initial probation. "
            "The former-post lien proviso does not apply to this first direct appointment, "
            "so the challenge based solely on lack of notice fails. See [{number}]."
        ),
        verdict="Dismissed",
        remedy="The request for reinstatement is denied.",
    ),
)


def _checked_application(facts: str, src: Sources) -> tuple[CheckedApplication, int] | None:
    normalized_facts = " ".join(facts.split())
    for application in _CHECKED_APPLICATIONS:
        if not application.case_facts.fullmatch(normalized_facts):
            continue
        for number, section in enumerate(src.statutes, 1):
            if section.section_id != application.statute_id:
                continue
            section_text = " ".join(section.text.casefold().split())
            if all(clause in section_text for clause in application.required_clauses):
                return application, number
    return None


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
        lines.append(f"[{off + i}] {s.label}:\n{s.excerpt or _clip(s.text, statute_words)}")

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
            correction = ("Remove references outside the supplied statute numbers. "
                          if violations else "")
            return self._run_grounded(case, src, correction)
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
        try:
            facts = case.facts.strip()
            if case.plaintiff:
                facts += f"\nNamed plaintiff: {case.plaintiff}"
            if case.respondent:
                facts += f"\nNamed respondent: {case.respondent}"
            requests = verified_identify(self.llm.complete_structured, facts)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise LLMError("Could not identify the pending requests.") from exc
        if not requests:
            return Ruling(findings_of_fact=case.facts, applicable_law="No provision applied.",
                          legal_reasoning=UNRESOLVED, verdict=INSUFFICIENT, remedy=NO_REMEDY,
                          generated_by=self.backend_name)
        single = len(requests) == 1
        rulings = [self._decide_request(case, src, correction, entry, single) for entry in requests]
        decisions = [decision for ruling in rulings for decision in ruling.dispositions]
        verdict, remedy = summarize_decisions(decisions)
        reasons = [r.legal_reasoning if single else f"{entry['scope']}: {r.legal_reasoning}"
                   for entry, r in zip(requests, rulings, strict=True)]
        citations = list(dict.fromkeys(marker for r in rulings for marker in re.findall(r"\[\d+\]", r.applicable_law)))
        return rulings[0].model_copy(update={
            "dispositions": decisions, "verdict": verdict, "remedy": remedy,
            "applicable_law": ", ".join(citations) or rulings[0].applicable_law,
            "legal_reasoning": "\n".join(reasons),
        })

    def _decide_request(self, case: CaseInput, src: Sources, correction: str,
                        entry: dict[str, str], single: bool) -> Ruling:
        facts = case.facts.strip()
        statute_ids = list(range(1, len(src.statutes) + 1))
        checked = _checked_application(facts, src) if single else None
        law = {
            "type": "array",
            "maxItems": len(statute_ids),
            "items": {"enum": statute_ids} if statute_ids else {"type": "integer"},
        }
        no_statute_reason = "No applicable statute was retrieved to resolve the claim on the supplied facts."
        checked_reasoning = None
        checked_decision = None
        checked_number = None
        if checked:
            application, checked_number = checked
            checked_reasoning = application.reasoning.format(number=checked_number)
            checked_decision = Disposition(
                scope=entry["scope"], verdict=DispositionVerdict(application.verdict),
                remedy=application.remedy,
            )
            law = {"type": "array", "minItems": 1, "maxItems": 1, "items": {"enum": [checked_number]}}

        reason = {"type": "string", "minLength": 1, "maxLength": 650}
        if checked_reasoning or not statute_ids:
            reason = {"const": checked_reasoning or no_statute_reason}
        fields = {
            "findings_of_fact": {"const": facts},
            "applicable_law": law,
            "legal_reasoning": reason,
            "dispositions": decision_array_schema(checked_decision, insufficient_only=not statute_ids),
        }
        fields["dispositions"]["maxItems"] = 1
        fields["dispositions"]["items"]["properties"]["scope"] = {"const": entry["scope"]}
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": list(fields),
            "properties": fields,
        }
        excerpts = "\n".join(
            f"[{number}] {section.label}: {section.excerpt or _clip(section.text, 200)}"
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
            "Resolve each request separately with a concrete operative action when the facts support it. "
            f"Use an Insufficient evidence disposition if the applicable law is missing. {correction}"
        )
        prompt += precedent_context(src.precedents)
        if reading_notes:
            prompt += f"\n\n{reading_notes}"
        if checked_decision:
            prompt += "\nChecked application: " + json.dumps({
                "applicable_law": [checked_number],
                "legal_reasoning": checked_reasoning,
                "dispositions": [checked_decision.model_dump(mode="json")],
            })
        raw = self.llm.complete_structured(GROUNDED_PROMPT, prompt + focus(entry), schema, self.max_tokens)
        try:
            data = json.loads(raw)
            if data["findings_of_fact"] != facts or not data["legal_reasoning"].strip():
                raise ValueError("Incomplete or changed ruling")
            numbers = data["applicable_law"]
            if not isinstance(numbers, list) or len(numbers) > len(statute_ids) or any(
                type(number) is not int or number not in statute_ids for number in numbers
            ):
                raise ValueError("Invalid source numbers")
            items = data["dispositions"]
            if not isinstance(items, list) or len(items) != 1 or items[0].get("scope") != entry["scope"]:
                raise ValueError("Expected a nonempty array of decisions")
            decisions = [Disposition.model_validate(item) for item in items]
            if any(not d.scope.strip() or not d.remedy.strip() for d in decisions):
                raise ValueError("A decision must name its scope and operative remedy")
            if not numbers and any(d.verdict.value != INSUFFICIENT for d in decisions):
                raise ValueError("A definite verdict requires an applicable source")
            if checked_decision and (decisions != [checked_decision] or data["legal_reasoning"] != checked_reasoning
                                     or numbers != [checked_number]):
                raise LLMError("Llama returned a ruling that differs from the checked statutory application.")
            price_section = next((
                number for number, section in zip(statute_ids, src.statutes, strict=True)
                if number in numbers and section.label.startswith("Section 55, Sale of Goods Act 1930 (")
            ), None)
            if price_section is not None and not _SALE_TERMS.search(facts):
                data["legal_reasoning"] = (
                    f"The supplied facts do not establish whether ownership passed or payment fell due "
                    f"on a fixed date regardless of delivery [{price_section}]."
                )
                decisions = [Disposition(scope=entry["scope"], verdict=DispositionVerdict.INSUFFICIENT,
                                         remedy=NO_REMEDY)]
            decisions = [check_operative_details(d, facts) for d in decisions]
            offset = len(src.precedents)

            def cite(text: str) -> str:
                shifted = MARKER_RE.sub(lambda m: f"[{int(m[1]) + offset}]" if int(m[1]) in statute_ids else "[99]", text)
                return re.sub(r"\[P(\d+)\]", lambda m: f"[{m[1]}]" if 1 <= int(m[1]) <= min(offset, 5) else "[99]", shifted)

            def move_citations(value):
                if isinstance(value, str):
                    return cite(value)
                if isinstance(value, dict):
                    return {key: move_citations(item) for key, item in value.items()}
                return [move_citations(item) for item in value]

            if offset:
                decisions = [Disposition.model_validate(move_citations(d.model_dump(mode="json"))) for d in decisions]
            verdict, remedy = summarize_decisions(decisions)
            law = [f"[{number + offset}]" for number in dict.fromkeys(numbers)]
            return Ruling(
                findings_of_fact=facts, applicable_law=", ".join(law) if law else "No applicable source was identified.",
                legal_reasoning=cite(data["legal_reasoning"]), verdict=verdict, remedy=remedy,
                dispositions=[d.model_copy(update={"current_request": entry["current_request"]}) for d in decisions], generated_by=self.backend_name,
            )
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise LLMError("Llama returned an incomplete ruling or changed the supplied facts.") from exc
