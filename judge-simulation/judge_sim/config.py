"""Runtime configuration, read from environment variables (prefix JUDGESIM_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"JUDGESIM_{name}", default)


@dataclass
class Settings:
    # --- corpus / index
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "data/judgments"))
    index_dir: str = field(default_factory=lambda: _env("INDEX_DIR", "artifacts/index"))
    constitution_path: str = field(default_factory=lambda: _env(
        "CONSTITUTION_PATH", str(Path(__file__).resolve().parents[2] / "output/constitution/constitution_articles.csv"),
    ))
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "220")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "40")))

    # --- embeddings: "sbert" (Sentence-Transformers) or "tfidf" (offline fallback / tests)
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "sbert"))
    sbert_model: str = field(
        default_factory=lambda: _env("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # --- vector store: "memory" (numpy, persisted to index_dir) or "pinecone"
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", "memory"))
    pinecone_index: str = field(default_factory=lambda: _env("PINECONE_INDEX", "legalmind-judgments"))
    pinecone_namespace: str = field(default_factory=lambda: _env("PINECONE_NAMESPACE", "judgments"))

    # --- hybrid retrieval
    semantic_weight: float = field(default_factory=lambda: float(_env("SEMANTIC_WEIGHT", "0.6")))
    candidate_pool: int = field(default_factory=lambda: int(_env("CANDIDATE_POOL", "50")))

    # --- LLM backend: "rule" (offline template), "openai" (any OpenAI-compatible server:
    #     vLLM, Ollama, TGI, LM Studio serving the fine-tuned LLaMA 3), "hf" (local transformers + PEFT)
    llm_backend: str = field(default_factory=lambda: _env("LLM_BACKEND", "rule"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "http://localhost:8001/v1"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "legalmind-llama3-8b"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "not-needed"))
    hf_base_model: str = field(default_factory=lambda: _env("HF_BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct"))
    hf_adapter_path: str = field(default_factory=lambda: _env("HF_ADAPTER_PATH", ""))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "120")))
    llm_max_retries: int = 2  # REL-1

    # --- outcome predictor
    predictor_path: str = field(default_factory=lambda: _env("PREDICTOR_PATH", "artifacts/outcome_model.joblib"))

    # --- citation guard
    max_regenerations: int = field(default_factory=lambda: int(_env("MAX_REGENERATIONS", "2")))


settings = Settings()
