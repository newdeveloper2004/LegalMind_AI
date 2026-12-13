"""Data models shared across Module 2 (Judge Simulation and Precedent Retrieval)."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Court(str, Enum):
    SCP = "Supreme Court of Pakistan"
    LHC = "Lahore High Court"
    SHC = "Sindh High Court"
    IHC = "Islamabad High Court"
    OTHER = "Other"


class Outcome(str, Enum):
    """Coarse verdict labels used by the outcome predictor."""

    ALLOWED = "allowed"            # appeal/petition/suit succeeds (claimant wins)
    DISMISSED = "dismissed"        # claimant loses
    PARTLY_ALLOWED = "partly_allowed"
    REMANDED = "remanded"          # sent back to lower forum
    UNKNOWN = "unknown"


# --------------------------------------------------------------------------- corpus

class Judgment(BaseModel):
    """One judgment in the precedent corpus."""

    doc_id: str
    case_name: str = ""
    court: Court = Court.OTHER
    year: Optional[int] = None
    citation: str = ""
    judges: list[str] = Field(default_factory=list)
    legal_area: str = ""
    case_type: str = ""
    outcome: Outcome = Outcome.UNKNOWN
    verdict_raw: str = ""
    remedy_granted: str = ""
    court_analysis: str = ""
    statutes_cited: list[str] = Field(default_factory=list)
    precedents_cited: list[str] = Field(default_factory=list)
    text: str
    source_url: str = ""
    source_file: str = ""


class StatuteSection(BaseModel):
    """One section of an Act from the PakLex statutes sub-dataset."""

    section_id: str
    act_name: str
    section_number: str
    section_title: str = ""
    text: str
    legal_area: str = ""
    source_url: str = ""

    @property
    def label(self) -> str:
        import re as _re

        num = self.section_number.strip()
        m = _re.match(r"^O(\w+)-r(\w+)$", num, _re.I)
        if m:
            head = f"Order {m.group(1)} Rule {m.group(2)}"
        elif num.lower().startswith("art"):
            head = num
        else:
            head = f"Section {num}"
        title = _re.sub(r"\s+", " ", self.section_title).strip()
        if len(title) > 90:
            title = title[:87] + "..."
        return f"{head}, {self.act_name}" + (f" ({title})" if title else "")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str


# --------------------------------------------------------------------------- request

class CaseInput(BaseModel):
    """FR2.1: case facts, legal area, jurisdiction, parties."""

    facts: str = Field(..., min_length=20, description="Plain-English description of the case facts")
    legal_area: str = Field("", description="e.g. Commercial, Civil, Constitutional, Family, Rent")
    jurisdiction: str = Field("", description="e.g. Federal, Punjab, Sindh")
    as_of_year: int | None = Field(None, ge=1800, le=2100, description="Year for filtering newer enactments")
    plaintiff: str = ""
    respondent: str = ""
    top_k: int = Field(5, ge=1, le=10)


# --------------------------------------------------------------------------- outputs

class Precedent(BaseModel):
    """FR2.3: a retrieved precedent card."""

    doc_id: str
    case_name: str
    year: Optional[int]
    court: str
    citation: str
    issue: str = ""
    posture: str = ""
    authority: str = ""
    key_holding: str
    remedy_granted: str = ""
    excerpt: str = Field("", description="Most relevant passage, shown when the card is expanded")
    outcome: Outcome = Outcome.UNKNOWN
    verdict_raw: str = ""
    case_type: str = ""
    score: float = 0.0
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    source_url: str = ""


class StatuteRef(BaseModel):
    section_id: str
    label: str
    text: str
    source_url: str = ""
    excerpt: str = ""


class OutcomePrediction(BaseModel):
    """FE-5: likely verdict with class probabilities."""

    label: Outcome
    confidence: float
    probabilities: dict[str, float]
    method: str
    explanation: str = ""


class DispositionVerdict(str, Enum):
    ALLOWED = "Allowed"
    DISMISSED = "Dismissed"
    PARTLY_ALLOWED = "Partly allowed"
    REMANDED = "Remanded"
    BAIL_GRANTED = "Bail granted"
    BAIL_REFUSED = "Bail refused"
    BAIL_CANCELLED = "Bail cancelled"
    ACQUITTED = "Acquitted"
    CONVICTED = "Convicted"
    MODIFIED = "Order modified"
    DIRECTIONS = "Disposed with directions"
    INSUFFICIENT = "Insufficient evidence"


class OrderChange(BaseModel):
    """One change to an earlier order and any part expressly preserved."""

    order: str = Field(min_length=1, max_length=140)
    change: str = Field(min_length=1, max_length=220)
    preserved: str = Field(default="", max_length=160)


class Disposition(BaseModel):
    """One decision on a claim, proceeding or party and the corresponding operative terms."""

    scope: str = Field(min_length=1, max_length=160)
    current_request: str = Field(default="", max_length=240)
    verdict: DispositionVerdict
    remedy: str = Field(min_length=1, max_length=360)
    remand_to: str = Field(default="", max_length=160)
    deadline: str = Field(default="", max_length=100)
    conditions: list[str] = Field(default_factory=list, max_length=5)
    order_changes: list[OrderChange] = Field(default_factory=list, max_length=3)

    def remedy_text(self) -> str:
        parts = [self.remedy]
        if self.remand_to:
            parts.append(f"Remand to {self.remand_to.rstrip('.')}.")
        if self.deadline:
            parts.append(f"Deadline: {self.deadline.rstrip('.')}.")
        parts.extend(condition.rstrip(".") + "." for condition in self.conditions)
        for item in self.order_changes:
            parts.append(f"{item.order.rstrip('.')}: {item.change.rstrip('.')}.")
            if item.preserved:
                parts.append(f"Preserved: {item.preserved.rstrip('.')}.")
        return " ".join(parts)


class Ruling(BaseModel):
    """FE-4 / FR2.4: structured ruling."""

    findings_of_fact: str
    applicable_law: str
    legal_reasoning: str
    verdict: str
    remedy: str
    dispositions: list[Disposition] = Field(default_factory=list)
    cited_precedents: list[str] = Field(default_factory=list, description="doc_ids of precedents cited")
    cited_statutes: list[str] = Field(default_factory=list, description="section_ids of statutes cited")
    generated_by: str = ""


class CitationAudit(BaseModel):
    """FE-6 / BR-5: result of the citation integrity check."""

    passed: bool
    allowed_citations: list[str]
    found_citations: list[str]
    removed_citations: list[str] = Field(default_factory=list)
    regenerations: int = 0


DISCLAIMER = (
    "This simulated ruling is AI-generated legal information, not professional legal advice, "
    "and does not predict how any court will actually decide. Consult a qualified lawyer."
)


class SimulationResult(BaseModel):
    simulation_id: str
    case: CaseInput
    precedents: list[Precedent]
    statutes: list[StatuteRef] = Field(default_factory=list)
    prediction: OutcomePrediction
    ruling: Ruling
    citation_audit: CitationAudit
    llm_backend: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER
