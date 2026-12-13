"""Unit tests on a tiny synthetic corpus. The judgments below are invented test fixtures,
not real cases; their citations use the real formats so the parsers are exercised."""
import json

import pytest

from judge_sim.agents import citation_guard as cg
from judge_sim.agents.judge_agent import JudgeSimulatorAgent, parse_ruling
from judge_sim.ingest import metadata as md
from judge_sim.ingest.loader import load_judgments
from judge_sim.llm.backends import StaticLLM
from judge_sim.pipeline import JudgeSimulationPipeline
from judge_sim.prediction.outcome import OutcomePredictor
from judge_sim.report.pdf import render_pdf
from judge_sim.retrieval.embedders import TfidfLsaEmbedder
from judge_sim.retrieval.hybrid import HybridIndex
from judge_sim.retrieval.statutes import StatuteIndex
from judge_sim.schemas import CaseInput, Outcome, StatuteSection

FILLER = " The learned counsel for the parties were heard at length and the record was perused with care." * 12

RECORDS = [
    {"judgment_id": "T-SC-1", "court": "Supreme Court of Pakistan", "case_title": "Alpha Traders v Beta Builders",
     "citation": "PLD 2010 SC 475", "year": 2010, "verdict": "Appeal Allowed", "case_type": "Commercial Dispute",
     "legal_area": "Contract Law", "statutes_cited": ["Contract Act 1872"],
     "full_text": "The appellant supplied construction materials to the respondent under a sale of goods agreement. "
                  "The respondent received the goods but failed to pay the sale price despite written demands." + FILLER +
                  " It is well settled that a buyer who accepts goods under a valid contract is bound to pay the price "
                  "with reasonable markup for delay. The appeal is allowed and the suit is decreed."},
    {"judgment_id": "T-LHC-2", "court": "Lahore High Court", "case_title": "Gamma Steel v Delta Cement",
     "citation": "2015 CLC 1234", "year": 2015, "verdict": "Appeal Allowed", "case_type": "Commercial Dispute",
     "legal_area": "Contract Law", "statutes_cited": ["Contract Act 1872"],
     "full_text": "Suit for the price of goods sold under a contract for steel. The defendant admitted receipt "
                  "of the goods but refused to pay on frivolous grounds." + FILLER +
                  " We hold that where goods are supplied and accepted the buyer cannot refuse payment. "
                  "The appeal is allowed."},
    {"judgment_id": "T-SHC-3", "court": "Sindh High Court", "case_title": "Epsilon v Province of Sindh",
     "citation": "2018 YLR 99", "year": 2018, "verdict": "Petition Dismissed", "case_type": "Constitutional Petition",
     "legal_area": "Constitutional Law", "statutes_cited": [],
     "full_text": "The petitioner challenged his transfer order from Karachi to Hyderabad as mala fide." + FILLER +
                  " Transfer and posting is the prerogative of the competent authority and no mala fide was shown. "
                  "The petition is dismissed."},
    {"judgment_id": "T-LHC-4", "court": "Lahore High Court", "case_title": "Zeta v Eta",
     "citation": "2019 MLD 555", "year": 2019, "verdict": "Petition Dismissed", "case_type": "Family Law",
     "legal_area": "Family Law", "statutes_cited": [],
     "full_text": "The petitioner sought custody of the minor and maintenance from the respondent." + FILLER +
                  " The welfare of the minor is the paramount consideration in custody matters. The petition is dismissed."},
]

STATUTES = [
    StatuteSection(section_id="CA-73", act_name="Contract Act 1872", section_number="73",
                   section_title="Compensation for loss or damage caused by breach of contract",
                   text="When a contract has been broken, the party who suffers by such breach is entitled to receive, "
                        "from the party who has broken the contract, compensation for any loss or damage caused to him."),
    StatuteSection(section_id="CPC-O20-r11", act_name="Code of Civil Procedure 1908", section_number="O20-r11",
                   section_title="Decree may direct payment by instalments",
                   text="Where and in so far as a decree is for the payment of money, the Court may for any sufficient "
                        "reason order that payment of the amount decreed shall be postponed or made by instalments."),
]

CASE = CaseInput(
    facts="The plaintiff supplied construction materials worth PKR 2,500,000 to the defendant under a supply "
          "agreement. The defendant received the goods but failed to pay despite written demands.",
    legal_area="Contract Law", jurisdiction="Punjab", plaintiff="ABC Traders", respondent="XYZ Builders",
)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    with (d / "j.jsonl").open("w") as fh:
        for r in RECORDS:
            fh.write(json.dumps(r) + "\n")
    return load_judgments(d)


@pytest.fixture(scope="module")
def index(corpus):
    return HybridIndex.build(corpus, TfidfLsaEmbedder(dim=16), chunk_words=60, chunk_overlap=10)


def make_pipeline(index, llm=None):
    return JudgeSimulationPipeline(index, OutcomePredictor(), StatuteIndex(STATUTES), JudgeSimulatorAgent(llm))


def test_loader_maps_paklex_fields(corpus):
    j = {x.doc_id: x for x in corpus}["T-SC-1"]
    assert j.case_name == "Alpha Traders v Beta Builders"
    assert j.court.name == "SCP" and j.year == 2010 and j.citation == "PLD 2010 SC 475"
    assert j.outcome == Outcome.ALLOWED and j.statutes_cited == ["Contract Act 1872"]


def test_citation_regex():
    text = "See PLD 2010 SC 475, 2015 SCMR 1234 and 2019 CLC 45 and PLD 2012 Lahore 88."
    assert md.find_citations(text) == ["PLD 2010 SC 475", "2015 SCMR 1234", "2019 CLC 45", "PLD 2012 LAHORE 88"]


def test_hybrid_retrieval_ranks_relevant_first(index):
    hits = index.search(CASE.facts, top_k=4, jurisdiction="Punjab")
    assert {h.judgment.doc_id for h in hits[:2]} == {"T-SC-1", "T-LHC-2"}


def test_template_pipeline_end_to_end(index):
    r = make_pipeline(index).run(CASE)
    assert {p.doc_id for p in r.precedents} == {"T-SC-1", "T-LHC-2"}
    assert r.prediction.label == Outcome.ALLOWED
    assert r.citation_audit.passed
    assert "Contract Act 1872" in r.ruling.applicable_law
    assert "2,500,000" in r.ruling.remedy
    assert r.statutes and r.statutes[0].section_id == "CA-73"
    pdf = render_pdf(r)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_llm_hallucinated_citation_is_regenerated(index):
    bad = ("FINDINGS OF FACT: Goods were supplied and not paid for.\nAPPLICABLE LAW: Sale of Goods Act 1930.\n"
           "LEGAL REASONING: As held in Imaginary Co v Fake Ltd (PLD 1999 SC 1) and [1], payment is due.\n"
           "VERDICT: Suit decreed.\nREMEDY: Pay PKR 2,500,000.")
    good = ("FINDINGS OF FACT: Goods were supplied and not paid for.\nAPPLICABLE LAW: [3]\n"
            "LEGAL REASONING: Following [1] and [2], a buyer who accepts goods must pay.\n"
            "VERDICT: Suit decreed.\nREMEDY: The defendant shall pay PKR 2,500,000 with costs.")
    llm = StaticLLM([bad, good])
    r = make_pipeline(index, llm).run(CASE)
    assert r.citation_audit.regenerations == 1 and r.citation_audit.passed
    assert "Imaginary" not in r.ruling.legal_reasoning
    assert "Alpha Traders v Beta Builders (PLD 2010 SC 475)" in r.ruling.legal_reasoning
    # second call was told what to fix
    assert "not in the SOURCES" in llm.calls[1][1]


def test_persistent_hallucination_is_stripped(index):
    bad = ("FINDINGS OF FACT: x\nAPPLICABLE LAW: y\nLEGAL REASONING: See PLD 1999 SC 1 and [9].\n"
           "VERDICT: Decreed.\nREMEDY: Pay.")
    r = make_pipeline(index, StaticLLM([bad])).run(CASE)
    assert "PLD 1999 SC 1" not in r.ruling.legal_reasoning
    assert cg.REMOVED in r.ruling.legal_reasoning
    assert set(r.citation_audit.removed_citations) >= {"PLD 1999 SC 1", "[9]"}


def test_parse_ruling_markdown_headings():
    raw = "**Findings of Fact:** a\n\n**Applicable Law:** b\n\n**Legal Reasoning:** c\n\n**Verdict:** d\n\n**Remedy:** e"
    r = parse_ruling(raw)
    assert (r.findings_of_fact, r.verdict, r.remedy) == ("a", "d", "e")


def test_index_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    again = HybridIndex.load(tmp_path)
    assert [h.judgment.doc_id for h in again.search(CASE.facts, 3)] == [h.judgment.doc_id for h in index.search(CASE.facts, 3)]
