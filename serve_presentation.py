"""Serve the presentation and the Saad Judge Simulation API on the same origin."""
from __future__ import annotations

import argparse
from getpass import getpass
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
JUDGE = ROOT / "judge-simulation"
WEB = ROOT / "web" / "dist"
TFIDF_INDEX = JUDGE / "artifacts" / "index"
SBERT_INDEX = JUDGE / "artifacts" / "kaggle-sbert" / "extracted" / "index"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4184)
    parser.add_argument("--index", type=Path, help="Use a specific retrieval index instead of automatic selection")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model-base-url", help="Authenticated inference endpoint base URL, ending in /v1")
    model.add_argument("--step900", metavar="URL", help="Connect to a step-900 llama.cpp endpoint and prompt for its key")
    parser.add_argument("--compact-rulings", action="store_true", help="Use shorter evidence excerpts for CPU inference")
    parser.add_argument("--grounded-rulings", action="store_true", help="Require a five-section JSON ruling on llama.cpp")
    parser.add_argument("--legalmind-format", action="store_true",
                        help="Use the LegalMind app's judge (application/legalmind_rag): its law and precedent "
                             "retrieval and the exact training prompt. Needs --model-base-url.")
    args = parser.parse_args()
    if args.legalmind_format and not args.model_base_url:
        parser.error("--legalmind-format needs --model-base-url (the LegalMind model server, ending in /v1).")
    if not (WEB / "index.html").is_file():
        parser.error("Build the web app before starting the presentation server.")

    if args.index and not (args.index / "index_meta.json").is_file():
        parser.error(f"No index was found at {args.index.resolve()}.")

    model_url = args.model_base_url
    model_key = os.environ.get("JUDGESIM_LLM_API_KEY")
    model_name = os.environ.get("JUDGESIM_LLM_MODEL", "legalmind-step900")
    if args.step900:
        model_url = args.step900.rstrip("/")
        try:
            address = urlsplit(model_url)
            local = address.hostname in {"localhost", "127.0.0.1", "::1"}
            valid_scheme = address.scheme == "https" or (local and address.scheme == "http")
            valid_url = (valid_scheme and address.hostname and address.path.endswith("/v1")
                         and not (address.username or address.password or address.query or address.fragment))
        except ValueError:
            valid_url = False
        if not valid_url:
            parser.error("--step900 requires an HTTPS URL ending in /v1 (HTTP is accepted on loopback).")
        if not model_key and sys.stdin.isatty():
            model_key = getpass("Step-900 API key: ").strip()
        model_name = "legalmind-step900"
    if model_url and not model_key:
        parser.error("Set JUDGESIM_LLM_API_KEY before connecting a model endpoint.")

    def ensure_tfidf_index() -> None:
        if (TFIDF_INDEX / "index_meta.json").is_file():
            return
        print("Building the CPU retrieval index from the local PakLex corpus.", flush=True)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
        subprocess.run(
            [
                sys.executable, "-m", "judge_sim", "build-index", "--embedder", "tfidf",
                "--out", str(TFIDF_INDEX),
                "--judgments", str(ROOT / "output/court_judgments/cleaned_judgments.jsonl.gz"),
                "--statutes", str(ROOT / "output/statutes/all_statutes.csv"),
            ],
            cwd=JUDGE, env=env, check=True,
        )

    sys.path.insert(0, str(JUDGE))
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles
    import uvicorn

    from judge_sim.api import create_router
    from judge_sim.config import Settings
    from judge_sim.service import load_pipeline

    settings = Settings(
        index_dir=str(args.index.resolve() if args.index else SBERT_INDEX),
        llm_backend="openai" if model_url else "rule",
        vector_store="memory",
        predictor_path=str(JUDGE / "artifacts" / "outcome_model.joblib"),
    )
    if model_url:
        settings.llm_base_url = model_url
        settings.llm_api_key = model_key or ""
        settings.llm_model = model_name
    if args.index:
        pipeline = load_pipeline(settings)
    else:
        pipeline = None
        if (SBERT_INDEX / "index_meta.json").is_file():
            try:
                pipeline = load_pipeline(settings)
            except Exception as exc:
                print(f"Sentence-BERT index could not load ({exc}). Trying TF-IDF.", flush=True)
        if pipeline is None:
            ensure_tfidf_index()
            settings.index_dir = str(TFIDF_INDEX)
            pipeline = load_pipeline(settings)
    print(f"Using {pipeline.index.embedder.name} retrieval from {settings.index_dir}", flush=True)
    if args.compact_rulings or args.step900:
        pipeline.judge.precedent_words = 65
        pipeline.judge.statute_words = 65
        pipeline.judge.max_tokens = 650
    pipeline.judge.grounded_rulings = bool(args.grounded_rulings or args.step900)
    qa = load_legal_qa(model_url, model_key, model_name)
    if args.legalmind_format:
        from judge_sim.legalmind_bridge import LegalMindPipeline

        pipeline = LegalMindPipeline(pipeline, model_url, model_key, model=model_name,
                                     retriever=qa.agent.r if qa else None)
        print(f"Judge: {pipeline.judge.backend_name}", flush=True)
    app = FastAPI(title="LegalMind Presentation")
    app.include_router(create_router(pipeline_factory=lambda: pipeline), prefix="/api/v1")
    if qa:
        mount_legal_qa(app, qa)
    mount_contract_intel(app)
    app.mount("/", StaticFiles(directory=WEB, html=True))
    uvicorn.run(app, host="127.0.0.1", port=args.port)


APPLICATION = ROOT / "application"


def load_legal_qa(model_url, model_key, model_name):
    """Load Fahad's Legal Q&A API (application/api/main.py: LangGraph agent, bge-m3 + BM25 search, reranker).
    Returns the module, or None when its search indexes are missing (run application/setup_app.py once)."""
    import importlib.util

    if not (APPLICATION / "output" / "rag" / "chunks.sqlite").is_file():
        print("Legal Q&A is unavailable: run application/setup_app.py once to download its search indexes.", flush=True)
        return None
    if model_url:   # the agent reads its model server from these (no model URL: demo answers, real search)
        os.environ.setdefault("LEGALMIND_LLM_URL", model_url)
        os.environ.setdefault("LEGALMIND_LLM_KEY", model_key or "")
        os.environ.setdefault("LEGALMIND_LLM_MODEL", model_name)
        if urlsplit(model_url).hostname in {"localhost", "127.0.0.1", "::1"}:
            os.environ.setdefault("LEGALMIND_BASE_LORA_OFF", "1")   # local llama.cpp: helper jobs without the LoRA
    try:
        spec = importlib.util.spec_from_file_location("legalmind_qa_api", APPLICATION / "api" / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # missing packages or indexes: the rest of the website still runs
        print(f"Legal Q&A is unavailable ({exc}). Install application/requirements-app.txt.", flush=True)
        return None
    print(f"Legal Q&A: /#chat (model: {module.agent.llm.name})", flush=True)
    return module


def mount_legal_qa(app, module) -> None:
    """Serve the Q&A API routes (/api/chat, /api/health, /api/source/..., ...) on the website's own server."""
    from fastapi.routing import APIRoute

    for route in module.app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            app.router.routes.append(route)


CONTRACT_INTEL = ROOT / "contract_intel"


def mount_contract_intel(app) -> None:
    """Serve Areeb's Contract Intelligence app (contract_intel/api/main.py: API + dashboard) on the same origin at
    /contract-intel/. The website's Contracts tab shows that dashboard unchanged."""
    import importlib.util

    # a separate SQLite file, so the website does not mix its jobs with the module's own CLI/dashboard workspace
    os.environ.setdefault("CONTRACT_INTEL_DB_PATH", str(CONTRACT_INTEL / "data" / "website.sqlite3"))
    (CONTRACT_INTEL / "data").mkdir(exist_ok=True)
    try:
        spec = importlib.util.spec_from_file_location("contract_intel_api", CONTRACT_INTEL / "api" / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # missing packages: the rest of the website still runs
        print(f"Contract Intelligence is unavailable ({exc}). Install contract_intel/requirements.txt.", flush=True)
        return
    app.mount("/contract-intel", module.app)
    print("Contract Intelligence: /contract-intel/", flush=True)


if __name__ == "__main__":
    main()
