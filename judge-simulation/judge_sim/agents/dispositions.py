"""Schema and normalization for the operative part of grounded rulings."""

from __future__ import annotations

import re

from ..schemas import Disposition, DispositionVerdict

INSUFFICIENT = DispositionVerdict.INSUFFICIENT.value
NO_REMEDY = "No remedy can be determined from the supplied facts and law."
MAX_DISPOSITIONS = 6

_ORDER_TERM = re.compile(
    r"(?<![\w\[])\d+(?:[,./-]\d+)*(?![\w\]])|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|fifty|hundred)\s+"
    r"(?:thousand|million|lakh|crore|days?|weeks?|months?|years?|surety|sureties)\b",
    re.I,
)
_BAIL_ACTION = re.compile(
    r"^\s*(?:(?P<leading>grant(?:ed)?|refus(?:e|ed)|den(?:y|ied)|cancel(?:l?ed)?)\s+"
    r"(?:(?:pre[- ]arrest|post[- ]arrest|anticipatory)\s+)?bail\b"
    r"|bail\s+(?:is\s+)?(?P<trailing>granted|refused|denied|cancelled|canceled)\b)",
    re.I,
)


def decision_array_schema(checked: Disposition | None = None, *, insufficient_only: bool = False) -> dict:
    fields = {
        "scope": {"type": "string", "minLength": 1, "maxLength": 160},
        "verdict": {"enum": [verdict.value for verdict in DispositionVerdict]},
        "remedy": {"type": "string", "minLength": 1, "maxLength": 360},
        "remand_to": {"type": "string", "maxLength": 160},
        "deadline": {"type": "string", "maxLength": 100},
        "order_changes": {
            "type": "array", "maxItems": 3,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["order", "change", "preserved"],
                "properties": {
                    "order": {"type": "string", "minLength": 1, "maxLength": 140},
                    "change": {"type": "string", "minLength": 1, "maxLength": 220},
                    "preserved": {"type": "string", "maxLength": 160},
                },
            },
        },
        "conditions": {
            "type": "array", "maxItems": 5, "items": {"type": "string", "minLength": 1, "maxLength": 160},
        },
    }
    if checked is not None:
        fields.update({k: {"const": v} for k, v in checked.model_dump(mode="json", exclude_defaults=True).items()})
    elif insufficient_only:
        fields["verdict"] = {"const": INSUFFICIENT}
        fields["remedy"] = {"const": NO_REMEDY}
    if checked or insufficient_only:
        fields["remand_to"] = {"const": ""}
        fields["deadline"] = {"const": ""}
        fields["conditions"]["maxItems"] = 0
        fields["order_changes"]["maxItems"] = 0
    return {
        "type": "array", "minItems": 1, "maxItems": 1 if checked or insufficient_only else MAX_DISPOSITIONS,
        "items": {
            "type": "object", "additionalProperties": False,
            "required": list(fields), "properties": fields,
        },
    }


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold().replace(",", "")))


def check_operative_details(decision: Disposition, facts: str) -> Disposition:
    """Suppress precise terms the user did not provide, while retaining the decision and its scope."""
    normalized_facts = f" {_normalized(facts)} "

    def supplied(text: str) -> bool:
        return all(f" {_normalized(match.group())} " in normalized_facts for match in _ORDER_TERM.finditer(text))

    def occurs(text: str) -> bool:
        return bool(_normalized(text)) and f" {_normalized(text)} " in normalized_facts

    remand_to = decision.remand_to.strip()
    if remand_to and f" {_normalized(remand_to.removeprefix('the '))} " not in normalized_facts:
        remand_to = ""
    return normalize_bail_verdict(decision.model_copy(update={
        "remand_to": remand_to,
        "deadline": decision.deadline if occurs(decision.deadline) else "",
        "order_changes": [
            item.model_copy(update={"preserved": item.preserved if supplied(item.preserved) else ""})
            for item in decision.order_changes if item.order.strip() and item.change.strip()
            and supplied(item.order) and supplied(item.change)
        ],
        "conditions": [item for item in decision.conditions
                       if _normalized(item) and f" {_normalized(item)} " in normalized_facts],
        "remedy": decision.remedy if supplied(decision.remedy) else "The specific terms of relief are unspecified.",
    }))


def normalize_bail_verdict(decision: Disposition) -> Disposition:
    """Use the specific bail type when the operative action is explicit."""
    if decision.verdict not in {
        DispositionVerdict.ALLOWED, DispositionVerdict.DISMISSED, DispositionVerdict.MODIFIED,
        DispositionVerdict.DIRECTIONS,
    }:
        return decision
    action_match = _BAIL_ACTION.match(decision.remedy)
    if action_match is None:
        return decision
    action = (action_match["leading"] or action_match["trailing"]).casefold()
    verdict = (
        DispositionVerdict.BAIL_GRANTED if action.startswith("grant") else
        DispositionVerdict.BAIL_CANCELLED if action.startswith("cancel") else DispositionVerdict.BAIL_REFUSED
    )
    return decision.model_copy(update={"verdict": verdict})


def summarize_decisions(decisions: list[Disposition]) -> tuple[str, str]:
    verdicts = {decision.verdict for decision in decisions}
    verdict = decisions[0].verdict.value if len(verdicts) == 1 else "Mixed outcomes"
    if len(decisions) == 1:
        return verdict, decisions[0].remedy_text()
    remedy = "\n".join(f"{d.scope} ({d.verdict.value}) — {d.remedy_text()}" for d in decisions)
    return verdict, remedy
