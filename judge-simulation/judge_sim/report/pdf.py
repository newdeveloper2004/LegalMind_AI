"""Downloadable PDF ruling report (FE-6 / FR2.5): case, five precedent cards, ruling and reasoning chain."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from ..schemas import SimulationResult

NAVY = colors.HexColor("#1f2a5a")
PURPLE = colors.HexColor("#5b3fd1")
LIGHT = colors.HexColor("#f2f0fb")
GREY = colors.HexColor("#6b7280")

_SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_SS["Title"], textColor=NAVY, fontSize=18, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=_SS["Normal"], textColor=GREY, alignment=TA_CENTER, fontSize=9)
H2 = ParagraphStyle("h2", parent=_SS["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("body", parent=_SS["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=GREY)
LABEL = ParagraphStyle("label", parent=BODY, fontName="Helvetica-Bold", textColor=PURPLE)
CARD_TITLE = ParagraphStyle("ct", parent=BODY, fontName="Helvetica-Bold", fontSize=10)
DISC = ParagraphStyle("disc", parent=SMALL, textColor=colors.HexColor("#92400e"))


def _p(text: str, style=BODY) -> Paragraph:
    return Paragraph(escape(text or "").replace("\n", "<br/>"), style)


def _kv_table(rows: list[tuple[str, str]], widths=(38 * mm, 132 * mm)) -> Table:
    t = Table([[_p(k, LABEL), _p(v)] for k, v in rows], colWidths=widths)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.HexColor("#e5e7eb")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _sections(rows: list[tuple[str, str]]) -> list:
    """Label + body paragraphs; unlike table rows these can break across pages."""
    out = []
    for k, v in rows:
        out += [_p(k, LABEL), _p(v), Spacer(1, 5)]
    return out


def _card(i: int, p) -> Table:
    year = str(p.year) if p.year else "n.d."
    head = _p(f"{i}. {p.case_name}", CARD_TITLE)
    meta = _p(f"{p.court} · {year} · {p.citation} · outcome: {p.verdict_raw or p.outcome.value} · "
              f"relevance {p.score:.2f}", SMALL)
    holding = Paragraph(f"<b>Relevant holding:</b> {escape(p.key_holding)}", BODY)
    rows = [[head], [meta], [holding]]
    if p.source_url:
        rows.append([_p(f"Source: {p.source_url}", SMALL)])
    t = Table(rows, colWidths=[170 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, PURPLE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def render_pdf(result: SimulationResult) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="LegalMind AI - Simulated Ruling", author="LegalMind AI")
    c = result.case
    story = [
        _p("LegalMind AI · Simulated Ruling Report", H1),
        _p(f"Module 2: Judge Simulation · generated {datetime.now():%d %b %Y %H:%M} · ID {result.simulation_id[:12]}", SUB),
        Spacer(1, 4), _p(result.disclaimer, DISC), Spacer(1, 4),
        _p("Case", H2),
        _kv_table([
            ("Parties", f"{c.plaintiff or 'Plaintiff'} v. {c.respondent or 'Respondent'}"),
            ("Legal area", c.legal_area or "Not stated"),
            ("Jurisdiction", c.jurisdiction or "Not stated"),
            ("Facts", c.facts),
        ]),
    ]

    r = result.ruling
    story += [_p("Ruling (Judge Simulator output)", H2), *_sections([
        ("Findings of fact", r.findings_of_fact),
        ("Applicable law", r.applicable_law),
        ("Legal reasoning", r.legal_reasoning),
        *[(d.scope, d.current_request) for d in r.dispositions if d.current_request],
        ("Verdict", r.verdict),
        ("Remedy", r.remedy),
    ])]
    story.append(_p(f"Related judgments ({len(result.precedents)})", H2))
    for i, p in enumerate(result.precedents, 1):
        story += [KeepTogether([_card(i, p), Spacer(1, 4)])]
    if not result.precedents:
        story.append(_p("No related judgment passed the relevance check."))

    pred = result.prediction
    probs = ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in pred.probabilities.items())
    chain = [
        ("1. Retrieval", f"Hybrid search over the judgment corpus returned "
                         f"{len(result.precedents)} precedents."),
        ("2. Law", f"{len(result.statutes)} statutory provisions retrieved: "
                   + ("; ".join(s.label for s in result.statutes) or "none") + "."),
        ("3. Outcome model", f"Predicted '{pred.label.value.replace('_', ' ')}' ({pred.confidence:.0%}) via "
                             f"{pred.method}. {pred.explanation} Probabilities: {probs or 'n/a'}."),
        ("4. Ruling", f"Generated by {r.generated_by or result.llm_backend}."),
        ("5. Citation check", ("Passed: every cited case and statute was retrieved."
                               if result.citation_audit.passed and not result.citation_audit.removed_citations
                               else f"{len(result.citation_audit.removed_citations)} unverified reference(s) removed "
                                    f"after {result.citation_audit.regenerations} regeneration(s).")),
    ]
    story += [_p("Reasoning chain", H2), _kv_table(chain)]
    story += [Spacer(1, 8), _p(result.disclaimer, DISC)]
    doc.build(story)
    return buf.getvalue()
