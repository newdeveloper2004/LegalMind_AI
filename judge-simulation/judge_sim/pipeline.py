"""LangGraph workflow for Module 2.

    retrieve_precedents -> retrieve_statutes -> predict_outcome -> simulate_ruling -> verify_citations
                                                                        ^                  |
                                                                        +-- violations ----+  (max N regenerations)
                                                                                           v
                                                                                        finalize

Pass a LangGraph checkpointer (e.g. RedisSaver from langgraph-checkpoint-redis) to satisfy REL-2:
state is checkpointed after every node, so an interrupted run resumes from the last completed step.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import citation_guard as cg
from .agents.judge_agent import JudgeSimulatorAgent
from .agents.precedent_agent import PrecedentRetrievalAgent, build_query
from .prediction.outcome import OutcomePredictor
from .retrieval.hybrid import HybridIndex
from .retrieval.statutes import StatuteIndex
from .schemas import (CaseInput, CitationAudit, OutcomePrediction, Precedent, Ruling, SimulationResult,
                      StatuteRef)


class SimState(TypedDict, total=False):
    simulation_id: str
    case: CaseInput
    precedents: list[Precedent]
    statutes: list[StatuteRef]
    prediction: OutcomePrediction
    ruling: Ruling
    violations: list[str]
    removed: list[str]
    regenerations: int
    audit: CitationAudit
    timings_ms: dict[str, float]
    result: SimulationResult


class JudgeSimulationPipeline:
    def __init__(self, index: HybridIndex, predictor: OutcomePredictor | None = None,
                 statutes: StatuteIndex | None = None, judge: JudgeSimulatorAgent | None = None,
                 max_regenerations: int = 2, n_statutes: int = 4, checkpointer: Any = None):
        self.precedent_agent = PrecedentRetrievalAgent(index)
        self.predictor = predictor or OutcomePredictor()
        self.statute_index = statutes
        self.judge = judge or JudgeSimulatorAgent()
        self.max_regenerations = max_regenerations
        self.n_statutes = n_statutes
        self.index = index
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ---------------------------------------------------------------- nodes
    @staticmethod
    def _timed(state: SimState, key: str, t0: float) -> dict[str, float]:
        t = dict(state.get("timings_ms", {}))
        t[key] = round((time.perf_counter() - t0) * 1000, 1)
        return t

    def _sources(self, state: SimState) -> cg.Sources:
        c = state["case"]
        return cg.Sources(state["precedents"], state.get("statutes", []), c.facts, (c.plaintiff, c.respondent))

    def retrieve_precedents(self, state: SimState) -> dict:
        t0 = time.perf_counter()
        return {"precedents": self.precedent_agent.run(state["case"]),
                "timings_ms": self._timed(state, "retrieve_precedents", t0)}

    def retrieve_statutes(self, state: SimState) -> dict:
        t0 = time.perf_counter()
        out: list[StatuteRef] = []
        if self.statute_index is not None:
            acts: list[str] = []
            for p in state["precedents"]:
                j = self.index.judgments.get(p.doc_id)
                if j:
                    acts.extend(j.statutes_cited)
            c = state["case"]
            query = build_query(c)
            out = (
                self.statute_index.search_grounded(c, query, acts, self.n_statutes)
                if self.judge.grounded_rulings
                else self.statute_index.search(query, state["precedents"], acts, c.legal_area, self.n_statutes)
            )
        return {"statutes": out, "timings_ms": self._timed(state, "retrieve_statutes", t0)}

    def predict_outcome(self, state: SimState) -> dict:
        t0 = time.perf_counter()
        c = state["case"]
        return {"prediction": self.predictor.predict(c.facts, state["precedents"], c.legal_area),
                "timings_ms": self._timed(state, "predict_outcome", t0)}

    def simulate_ruling(self, state: SimState) -> dict:
        t0 = time.perf_counter()
        ruling = self.judge.run(state["case"], self._sources(state), state["prediction"], state.get("violations"))
        key = "simulate_ruling" if not state.get("violations") else f"regenerate_{state.get('regenerations', 0)}"
        return {"ruling": ruling, "timings_ms": self._timed(state, key, t0)}

    def verify_citations(self, state: SimState) -> dict:
        _, bad = cg.find_violations(state["ruling"], self._sources(state))
        if not bad:
            return {"violations": []}
        if self.judge.llm is not None and state.get("regenerations", 0) < self.max_regenerations:
            return {"violations": bad, "regenerations": state.get("regenerations", 0) + 1}
        # out of retries: strip what is still unverified
        return {"ruling": cg.strip_violations(state["ruling"], bad), "violations": [],
                "removed": list(dict.fromkeys(state.get("removed", []) + bad))}

    def _route(self, state: SimState) -> str:
        return "simulate_ruling" if state.get("violations") else "finalize"

    def finalize(self, state: SimState) -> dict:
        src = self._sources(state)
        audit = cg.audit(state["ruling"], src, state.get("regenerations", 0), state.get("removed"))
        ruling = cg.render_markers(state["ruling"], src)
        result = SimulationResult(
            simulation_id=state["simulation_id"], case=state["case"], precedents=state["precedents"],
            statutes=state.get("statutes", []), prediction=state["prediction"], ruling=ruling,
            citation_audit=audit, llm_backend=self.judge.backend_name,
            timings_ms=state.get("timings_ms", {}),
        )
        return {"audit": audit, "result": result}

    def _build(self) -> StateGraph:
        g = StateGraph(SimState)
        for name in ("retrieve_precedents", "retrieve_statutes", "predict_outcome", "simulate_ruling",
                     "verify_citations", "finalize"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "retrieve_precedents")
        g.add_edge("retrieve_precedents", "retrieve_statutes")
        g.add_edge("retrieve_statutes", "predict_outcome")
        g.add_edge("predict_outcome", "simulate_ruling")
        g.add_edge("simulate_ruling", "verify_citations")
        g.add_conditional_edges("verify_citations", self._route, {"simulate_ruling": "simulate_ruling",
                                                                  "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g

    # ---------------------------------------------------------------- API
    def run(self, case: CaseInput, simulation_id: Optional[str] = None) -> SimulationResult:
        sid = simulation_id or uuid.uuid4().hex
        t0 = time.perf_counter()
        state = self.graph.invoke({"simulation_id": sid, "case": case, "regenerations": 0, "timings_ms": {}},
                                  config={"configurable": {"thread_id": sid}})
        result: SimulationResult = state["result"]
        result.timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return result

    def search_precedents(self, case: CaseInput) -> list[Precedent]:
        return self.precedent_agent.run(case)
