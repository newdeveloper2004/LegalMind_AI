"""Wire the pipeline from saved artifacts according to Settings."""
from __future__ import annotations

import logging
from pathlib import Path

from .agents.judge_agent import JudgeSimulatorAgent
from .config import Settings, settings as default_settings
from .llm.backends import make_llm
from .pipeline import JudgeSimulationPipeline
from .prediction.outcome import OutcomePredictor
from .retrieval.hybrid import HybridIndex
from .retrieval.statutes import StatuteIndex, load_constitution

log = logging.getLogger(__name__)


def load_pipeline(s: Settings | None = None, checkpointer=None) -> JudgeSimulationPipeline:
    s = s or default_settings
    store = None
    if s.vector_store == "pinecone":
        from .retrieval.vector_store import PineconeVectorStore

        store = PineconeVectorStore(s.pinecone_index, s.pinecone_namespace)
    index = HybridIndex.load(s.index_dir, store=store, semantic_weight=s.semantic_weight,
                             candidate_pool=s.candidate_pool)
    constitution = load_constitution(s.constitution_path) if s.constitution_path and Path(s.constitution_path).is_file() else []
    statutes = StatuteIndex.load(s.index_dir, constitution) if constitution or (Path(s.index_dir) / "statutes.jsonl.gz").is_file() else None
    predictor = OutcomePredictor.load(s.predictor_path) if Path(s.predictor_path).exists() else OutcomePredictor()
    if predictor.pipeline is None:
        log.warning("no trained outcome model at %s; using precedent vote only", s.predictor_path)
    judge = JudgeSimulatorAgent(make_llm(s))
    return JudgeSimulationPipeline(index, predictor, statutes, judge, s.max_regenerations, checkpointer=checkpointer)
