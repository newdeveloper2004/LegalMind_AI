"""FastAPI router for Module 2. Mount it in the main backend with:

    from judge_sim.api import create_router
    app.include_router(create_router(), prefix="/api/v1")

FR2.7 (save to the user's case history) belongs to the main backend's PostgreSQL layer; this
router keeps results in a small in-memory store behind the `HistoryStore` interface so the
backend can swap in its own repository.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Callable, Optional, Protocol

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from .llm.backends import LLMError
from .pipeline import JudgeSimulationPipeline
from .report.pdf import render_pdf
from .schemas import CaseInput, Precedent, SimulationResult

log = logging.getLogger(__name__)


class HistoryStore(Protocol):
    def put(self, result: SimulationResult, user_id: Optional[str] = None) -> None: ...
    def get(self, simulation_id: str, user_id: Optional[str] = None) -> Optional[SimulationResult]: ...


class InMemoryHistory:
    def __init__(self, capacity: int = 500):
        self.items: OrderedDict[str, SimulationResult] = OrderedDict()
        self.capacity = capacity

    def put(self, result, user_id=None):
        self.items[result.simulation_id] = result
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)

    def get(self, simulation_id, user_id=None):
        return self.items.get(simulation_id)


def create_router(pipeline_factory: Callable[[], JudgeSimulationPipeline] | None = None,
                  history: HistoryStore | None = None) -> APIRouter:
    router = APIRouter(prefix="/judge-simulation", tags=["Module 2: Judge Simulation"])
    history = history or InMemoryHistory()
    _cache: dict[str, JudgeSimulationPipeline] = {}

    def pipeline() -> JudgeSimulationPipeline:
        if "p" not in _cache:
            if pipeline_factory is None:
                from .service import load_pipeline

                _cache["p"] = load_pipeline()
            else:
                _cache["p"] = pipeline_factory()
        return _cache["p"]

    @router.get("/health")
    def health():
        p = pipeline()
        return {"status": "ok", "judgments": len(p.index.judgments), "chunks": len(p.index.chunks),
                "statutes": len(p.statute_index.sections) if p.statute_index else 0,
                "retrieval_embedder": p.index.embedder.name,
                "llm_backend": p.judge.backend_name,
                "outcome_model": p.predictor.metrics or "precedent-vote only"}

    @router.post("/precedents", response_model=list[Precedent])
    async def search_precedents(case: CaseInput):
        """FR2.2 / FR2.3: top precedents only (fast path, no ruling)."""
        return await run_in_threadpool(pipeline().search_precedents, case)

    @router.post("/simulate", response_model=SimulationResult)
    async def simulate(case: CaseInput):
        """FR2.2-FR2.4: precedents, outcome prediction and the structured ruling."""
        try:
            result = await run_in_threadpool(pipeline().run, case)
        except LLMError as e:  # REL-1: clear error, never a partial ruling
            raise HTTPException(status_code=503, detail=f"Ruling could not be generated: {e}") from e
        history.put(result)
        return result

    @router.get("/simulations/{simulation_id}", response_model=SimulationResult)
    def get_simulation(simulation_id: str):
        r = history.get(simulation_id)
        if r is None:
            raise HTTPException(404, "simulation not found")
        return r

    @router.get("/simulations/{simulation_id}/pdf")
    def download_pdf(simulation_id: str):
        """FR2.5: ruling and precedent cards as a PDF."""
        r = history.get(simulation_id)
        if r is None:
            raise HTTPException(404, "simulation not found")
        return Response(render_pdf(r), media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="legalmind-ruling-{simulation_id[:8]}.pdf"'})

    return router


def create_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="LegalMind AI - Judge Simulation", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.include_router(create_router(), prefix="/api/v1")
    return app
