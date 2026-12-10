"""Serve the presentation and the Saad Judge Simulation API on the same origin."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JUDGE = ROOT / "judge-simulation"
WEB = ROOT / "web" / "dist"
TFIDF_INDEX = JUDGE / "artifacts" / "index"
SBERT_INDEX = JUDGE / "artifacts" / "kaggle-sbert" / "extracted" / "index"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4184)
    parser.add_argument("--index", type=Path, help="Use a specific retrieval index instead of automatic selection")
    parser.add_argument("--model-base-url", help="Authenticated inference endpoint base URL, ending in /v1")
    parser.add_argument("--compact-rulings", action="store_true", help="Use shorter evidence excerpts for CPU inference")
    parser.add_argument("--grounded-rulings", action="store_true", help="Require a five-section JSON ruling on llama.cpp")
    args = parser.parse_args()
    if not (WEB / "index.html").is_file():
        parser.error("Build the web app before starting the presentation server.")

    if args.index and not (args.index / "index_meta.json").is_file():
        parser.error(f"No index was found at {args.index.resolve()}.")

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
        llm_backend="openai" if args.model_base_url else "rule",
        vector_store="memory",
        predictor_path=str(JUDGE / "artifacts" / "outcome_model.joblib"),
    )
    if args.model_base_url:
        if not os.environ.get("JUDGESIM_LLM_API_KEY"):
            parser.error("Set JUDGESIM_LLM_API_KEY before connecting a hosted model.")
        settings.llm_base_url = args.model_base_url
        settings.llm_model = os.environ.get("JUDGESIM_LLM_MODEL", "legalmind-step900")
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
    if args.compact_rulings:
        pipeline.judge.precedent_words = 65
        pipeline.judge.statute_words = 65
        pipeline.judge.max_tokens = 650
    pipeline.judge.grounded_rulings = args.grounded_rulings
    app = FastAPI(title="LegalMind Presentation")
    app.include_router(create_router(pipeline_factory=lambda: pipeline), prefix="/api/v1")
    app.mount("/", StaticFiles(directory=WEB, html=True))
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
