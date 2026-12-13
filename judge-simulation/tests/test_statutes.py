from judge_sim.agents.judge_agent import build_user_prompt
from judge_sim.retrieval.legal_references import CONSTITUTION
from judge_sim.retrieval.statutes import StatuteIndex, load_constitution
from judge_sim.schemas import CaseInput, StatuteSection


def section(section_id, act, number, text="This provision applies to the proceedings described in this Act."):
    return StatuteSection(section_id=section_id, act_name=act, section_number=number, text=text)


def test_exact_references_resolve_grouped_sections_order_rules_and_version():
    index = StatuteIndex([
        section("cpc-o9-r13", "Code of Civil Procedure 1908", "O9-r13"),
        section("arb-30", "Arbitration Act 1940", "30"),
        section("arb-33", "Arbitration Act 1940", "33"),
        section("companies-old", "Companies Act 1913", "10"),
        section("companies-new", "Companies Act 2017", "10"),
    ])
    query = "Order IX, Rule 13 CPC applies. Sections 30 and 33 of the Arbitration Act, 1940 are also cited."
    assert [r.section_id for r in index.search(query)][:3] == ["cpc-o9-r13", "arb-30", "arb-33"]
    assert index.citations.find("Section 10 of the Companies Act") == []
    assert [r.section.section_id for r in index.citations.find("Section 10 of the Companies Act, 2017")] == [
        "companies-new",
    ]
    assert [r.section.section_id for r in index.citations.find("§30 and s.33 of the Arbitration Act 1940")] == [
        "arb-30", "arb-33",
    ]


def test_constitution_merges_into_prebuilt_index_without_duplicating_articles(tmp_path):
    original = [section("arb-30", "Arbitration Act 1940", "30")]
    StatuteIndex(original).save(tmp_path)
    csv_path = tmp_path / "constitution.csv"
    csv_path.write_text(
        "article_number,article_title,article_text,source_url\n"
        "199,Jurisdiction of High Court,(1) The High Court may consider a constitutional petition.,https://example.org/constitution\n"
        "184,Omitted,Article omitted.,https://example.org/constitution\n",
        encoding="utf-8",
    )
    articles = load_constitution(csv_path)
    index = StatuteIndex.load(tmp_path, articles)
    index.save(tmp_path)
    again = StatuteIndex.load(tmp_path, articles)
    assert len(again.sections) == len(again.bm25.ids) == 2
    ruling_article = again.search("The petitioner applies under Article 199 of the Constitution.")[0]
    assert ruling_article.section_id == "ConstitutionPakistan1973-art199"
    assert ruling_article.label.startswith(f"Article 199, {CONSTITUTION}")
    assert ruling_article.source_url == "https://example.org/constitution"


def test_exact_and_bail_retrieval_keep_subsection_complete_in_model_prompt():
    first = "(1) " + ("The court may grant bail under the stated conditions. " * 45).strip()
    second = (
        "(2) Where further inquiry is required, the accused may be released pending that inquiry. "
        "Provided that the appearance bond shall follow the requirements of this Chapter."
    )
    third = "(3) The court shall record its reasons under sub-section\n(2) in writing."
    statute = section(
        "CodeofCriminalProcedure1898-s497", "Code of Criminal Procedure 1898", "497",
        f"{first}\n{second}\n{third}",
    )
    index = StatuteIndex([statute])
    case = CaseInput(
        facts="The prisoner asks for post-arrest bail and relies on Section 497(2) CrPC.",
        legal_area="Criminal Law",
    )
    exact = index.search_grounded(case, case.facts, [], 4)[0]
    assert exact.text == statute.text
    assert exact.excerpt == second
    assert second in build_user_prompt(case, [], [exact], None, statute_words=10)
    inferred = index.search("The accused seeks post-arrest bail on grounds of further inquiry.", legal_area=case.legal_area)[0]
    assert first in inferred.excerpt and second in inferred.excerpt
    other = section("ppc-302", "Pakistan Penal Code 1860", "302")
    bail_first = StatuteIndex([statute, other]).search(
        "Charged under section 302 PPC. The accused seeks post-arrest bail.",
        legal_area=case.legal_area,
        top_k=1,
    )
    assert [r.section_id for r in bail_first] == [statute.section_id]


def test_private_employment_termination_still_searches_available_law():
    index = StatuteIndex([
        section("private-termination", "Employment Act", "1", "The employer must give notice of termination."),
        section("CivilServantsAct1973-s11", "Civil Servants Act 1973", "11"),
    ])
    case = CaseInput(facts="The private employer terminated the worker without notice.", legal_area="Employment Law")
    statutes = index.search_grounded(case, case.facts, [], 4)
    assert statutes[0].section_id == "private-termination"


def test_overlong_unbroken_passage_is_skipped_for_compact_evidence():
    index = StatuteIndex([
        section("overlong", "Employment Act", "1", "Termination " * 4_000),
        section("short", "Employment Act", "2", "The employer must give notice of termination."),
    ])
    results = index.search("Section 1 and 2 of the Employment Act on termination.")
    assert [ref.section_id for ref in results] == ["short"]

def test_website_retrieval_prefers_domestic_arbitration_and_filters_future_enactments():
    index = StatuteIndex([
        section("ArbitrationAct1940-s16", "Arbitration Act 1940", "16",
                "The court may remit the award or a matter referred to arbitration for reconsideration."),
        section("ArbitrationAct1940-s30", "Arbitration Act 1940", "30",
                "The court may set aside the award when procedural requirements are not met."),
        section("future", "Arbitration Rules 2030", "2", "The arbitration award procedure and the award can be challenged."),
    ])
    case = CaseInput(facts="The dispute went to arbitration, resulting in an award the applicant now challenges.",
                     as_of_year=2025)
    result = index.search_grounded(case, case.facts, [], 4)
    assert [ref.section_id for ref in result] == ["ArbitrationAct1940-s30", "ArbitrationAct1940-s16"]


def test_exact_citation_supports_dotted_codes_and_slash_grouped_sections():
    index = StatuteIndex([
        section("narcotics9", "Control of Narcotic Substances Act 1997", "9"),
        section("narcotics15", "Control of Narcotic Substances Act 1997", "15"),
        section("crpc173", "Code of Criminal Procedure 1898", "173"),
    ])
    hits = index.citations.find("Sections 9(c)/15 CNSA and a report u/s 173 Cr.P.C.")
    assert [(ref.section.section_id, ref.subsections) for ref in hits] == [
        ("narcotics9", ("c",)), ("narcotics15", ()), ("crpc173", ()),
    ]
