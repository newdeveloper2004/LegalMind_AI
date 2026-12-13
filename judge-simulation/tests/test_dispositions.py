import json

from judge_sim.agents.citation_guard import Sources, find_violations
from judge_sim.agents.judge_agent import JudgeSimulatorAgent
from judge_sim.llm.backends import OpenAICompatLLM
from judge_sim.schemas import CaseInput, Outcome, OutcomePrediction, StatuteRef


class RecordedCompletion(OpenAICompatLLM):
    def __init__(self, decisions, applicable_law=None):
        self.decisions = decisions
        self.applicable_law = [1] if applicable_law is None else applicable_law

    def complete_structured(self, system, user, schema, max_tokens):
        if "requests" in schema["required"]:
            assert "STATUTORY EXCERPTS" not in user
            return json.dumps({"requests":[{"scope":d["scope"], "current_request":d.get("current_request", d["scope"])}
                                           for d in self.decisions]})
        self.decision_prompt = user
        assert "dispositions" in schema["required"]
        assert "conditions" in schema["properties"]["dispositions"]["items"]["properties"]
        return json.dumps({
            "findings_of_fact": schema["properties"]["findings_of_fact"]["const"],
            "applicable_law": self.applicable_law,
            "legal_reasoning": getattr(self, "reasoning", "Apply the supplied statute to each request [1]."),
            "dispositions": [d for d in self.decisions if d["scope"] == schema["properties"]["dispositions"]["items"]["properties"]["scope"]["const"]],
        })


def run_grounded(facts, decisions):
    agent = JudgeSimulatorAgent(RecordedCompletion(decisions))
    agent.grounded_rulings = True
    section = StatuteRef(section_id="fixture", label="Section 1, Fixture Act",
                         text="Each request is decided separately according to the grounds shown.")
    source = Sources([], [section], facts)
    prediction = OutcomePrediction(label=Outcome.UNKNOWN, confidence=0, probabilities={}, method="none")
    return agent.run(CaseInput(facts=facts), source, prediction), source


def test_bail_granted_and_refused_are_separate_decisions_and_conditions_stay_with_the_party():
    facts = "A and B request bail. The application for A specifies a bond of Rs. 50,000 and one surety."
    ruling, _ = run_grounded(facts, [
        {"scope": "A's bail application", "verdict": "Allowed", "remedy": "Grant bail to A.",
         "conditions": ["bond of Rs. 50,000", "one surety", "surrender passport"]},
        {"scope": "B's bail application", "verdict": "Bail refused", "remedy": "Refuse bail to B."},
    ])
    assert ruling.verdict == "Mixed outcomes"
    assert [d.current_request for d in ruling.dispositions] == ["A's bail application", "B's bail application"]
    assert ruling.dispositions[0].conditions == ["bond of Rs. 50,000", "one surety"]
    assert ruling.dispositions[1].conditions == []
    assert "A's bail application (Bail granted)" in ruling.remedy
    assert "B's bail application (Bail refused)" in ruling.remedy


def test_remand_forum_and_deadline_are_kept_when_supplied():
    ruling, _ = run_grounded(
        "The claimant asks for a remand to the Senior Civil Judge Islamabad within 30 days.",
        [{"scope": "claimant", "verdict": "Remanded", "remedy": "Set aside the order for a fresh hearing.",
          "remand_to": "Senior Civil Judge Islamabad", "deadline": "within 30 days"}],
    )
    assert ruling.verdict == "Remanded"
    assert "Senior Civil Judge Islamabad" in ruling.remedy
    assert "within 30 days" in ruling.remedy


def test_remand_drops_an_invented_forum_deadline_and_unverified_reference():
    ruling, sources = run_grounded(
        "The appellant asks the reviewing court to send the dispute back for a new hearing.",
        [{"scope": "appellant [99]", "verdict": "Remanded", "remedy": "Set aside the order for a fresh hearing.",
          "remand_to": "Federal Service Tribunal", "deadline": "seven days"}],
    )
    assert ruling.dispositions[0].remand_to == ruling.dispositions[0].deadline == ""
    assert find_violations(ruling, sources)[1] == ["[99]"]

def test_modified_order_remains_structured_when_review_request_is_dismissed():
    ruling, sources = run_grounded(
        "The applicant challenges the existing maintenance order of Rs. 25,000 and asks to retain annual review.",
        [{"scope": "applicant", "verdict": "Dismissed", "remedy": "Dismiss the review.",
          "order_changes": [
              {"order": "Maintenance order", "change": "Specify payment of Rs. 25,000.",
               "preserved": "Annual review [99]"},
              {"order": "Separate decree", "change": "Replace the award with Rs. 80,000."},
          ]}],
    )
    assert ruling.verdict == "Dismissed"
    assert len(ruling.dispositions[0].order_changes) == 1
    assert ruling.dispositions[0].order_changes[0].order == "Maintenance order"
    assert "80,000" not in ruling.remedy
    assert find_violations(ruling, sources)[1] == ["[99]"]

def test_website_grounded_statute_numbers_are_independent_of_precedent_cards():
    from judge_sim.agents.citation_guard import render_markers
    from judge_sim.schemas import Precedent

    case = CaseInput(facts="The applicant asks the court to dismiss the case for failure to meet a statutory condition.")
    precedent = Precedent(doc_id="p1", case_name="First case", year=2020, court="High Court",
                          citation="2020 SCMR 123", key_holding="Prior case decided another dispute.")
    authority = StatuteRef(section_id="law", label="Section 1, Fixture Act",
                           text="The statutory condition applies to each claim.")
    backend = RecordedCompletion([{"scope": "applicant", "verdict": "Dismissed", "remedy": "Dismiss the case."}])
    agent = JudgeSimulatorAgent(backend)
    agent.grounded_rulings = True
    sources = Sources([precedent], [authority], case.facts)
    prediction = OutcomePrediction(label=Outcome.UNKNOWN, confidence=0, probabilities={}, method="none")
    ruling = agent.run(case, sources, prediction)
    assert "[P1]" in backend.decision_prompt
    assert precedent.key_holding in backend.decision_prompt
    result = render_markers(ruling, sources)
    assert result.cited_precedents == []
    assert result.cited_statutes == ["law"]
    assert "Section 1, Fixture Act" in result.legal_reasoning

    backend.reasoning = "Compare [P1] and apply the statutory condition [1]."
    cited = render_markers(agent.run(case, sources, prediction), sources)
    assert cited.cited_precedents == ["p1"]
    assert cited.cited_statutes == ["law"]
    backend.reasoning = "Unretrieved authority [P2]."
    assert find_violations(agent.run(case, sources, prediction), sources)[1] == ["[99]"]

def test_planner_retains_separate_requests_from_same_party():
    from judge_sim.agents.request_plan import identify

    first = {"scope": "Tenant", "current_request": "Set aside the eviction order."}
    second = {"scope": "Tenant", "current_request": "Return the security deposit."}

    def plan(system, user, schema, cap):
        assert user == "CASE FACTS:\nThe tenant challenges eviction and seeks return of the security deposit."
        return json.dumps({"requests": [first, second, first]})

    assert identify(plan, "The tenant challenges eviction and seeks return of the security deposit.") == [first, second]


def test_request_role_check_distinguishes_history_opposition_and_cross_filing():
    from judge_sim.agents.request_plan import supported_request

    facts = ('Ali was found dead. Sana previously filed a petition. The court dismissed it. '
             'Raza now seeks bail. Hamid opposes bail. The respondent separately filed a cross-appeal.')
    for actor in ('Ali', 'Sana', 'Hamid'):
        assert not supported_request(actor, 'Grant bail', facts)
    assert supported_request('Raza', 'Grant bail', facts)
    assert supported_request('Respondent', 'Set aside the order', facts)
    assert not supported_request('Raza', 'Grant maintenance', facts)


def test_unverified_victim_does_not_receive_a_ruling():
    ruling, _ = run_grounded('Ali was found dead. His father reported the death to police.', [
        {'scope': 'Ali', 'current_request': 'Grant bail', 'verdict': 'Allowed', 'remedy': 'Grant bail.'}])
    assert not ruling.dispositions
    assert 'do not identify' in ruling.legal_reasoning
