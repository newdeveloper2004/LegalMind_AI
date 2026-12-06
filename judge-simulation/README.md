# LegalMind AI · Module 2: Judge Simulation and Precedent Retrieval

A user describes a case. The module retrieves the five most relevant Pakistani precedents and the matching statute sections, estimates the likely outcome, and writes a structured ruling (findings of fact, applicable law, legal reasoning, verdict, remedy). Every case and statute it cites comes from what was retrieved. The result can be downloaded as a PDF.

| SRS item | Where |
| --- | --- |
| FE-1 vector store of judgments | `retrieval/hybrid.py`, `retrieval/vector_store.py` (in-memory or Pinecone) |
| FE-2 / FR2.2 hybrid Sentence-BERT + BM25 | `retrieval/embedders.py`, `retrieval/bm25.py`, `retrieval/hybrid.py` |
| FE-3 / FR2.3 precedent cards (name, year, court, citation, key holding) | `agents/precedent_agent.py` |
| FE-4 / FR2.4 structured ruling | `agents/judge_agent.py` |
| FE-5 outcome prediction | `prediction/outcome.py` |
| FE-6 / BR-5 citation integrity | `agents/citation_guard.py` (check, regenerate up to 2×, then strip) |
| FR2.5 PDF report | `report/pdf.py` |
| BR-4 disclaimer | `schemas.DISCLAIMER`, shown on every result and in the PDF |
| REL-1 retries / clear error | `llm/backends.py` (2 retries), API returns 503, never a partial ruling |
| REL-2 checkpoints | `pipeline.py` takes any LangGraph checkpointer (use `RedisSaver`) |
| PER-3 retrieval < 3 s | measured ~0.2 s p50 over 155k chunks (see below) |

## How it works

```
CaseInput ─▶ retrieve_precedents ─▶ retrieve_statutes ─▶ predict_outcome ─▶ simulate_ruling ─▶ verify_citations ─▶ finalize
             (SBERT + BM25,          (BM25 over 26k       (classifier +        (LLaMA 3 or          │  violations? regenerate
              court prior)            sections, boosted    precedent vote)      template)           ◀──┘  (max 2, then strip)
                                      by Acts the
                                      precedents cite)
```

* **Data.** `output/court_judgments/cleaned_judgments.jsonl.gz` (8,563 judgments: SCP, LHC, SHC and IHC) and `output/statutes/all_statutes.csv`. The loader maps the PakLex fields (`judgment_id`, `case_title`, `verdict`, `statutes_cited`, `court_analysis`, …) and also accepts other JSON, JSONL, CSV, TXT or PDF files, inferring missing metadata from the text.
* **Prompt format.** The judge prompt uses the same shape as the fine-tuning data in `scripts/09_build_finetune_data.py`: the `judicial_simulation` system prompt, then `SOURCES:\n[1] Judgment <id> (<court>, <year>) …`, then `QUESTION:`. The model therefore sees at run time what it was trained on. Precedents are numbered [1]–[5] and statutes [6]–[9].
* **Swappable LLM.** Set `JUDGESIM_LLM_BACKEND`:
  * `rule` (default): a deterministic template ruling built only from retrieved material. The pipeline runs before the model is ready.
  * `openai`: any OpenAI-compatible server (vLLM, Ollama, TGI, LM Studio) serving the fine-tuned LLaMA 3 8B. This is the recommended deployment and matches the fine-tuning guide's "merge adapter, serve with vLLM".
  * `hf`: loads the base model in 4-bit plus the QLoRA adapter in-process (needs CUDA).
  * Anything else: subclass `LLMBackend` and implement `_complete`.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD

# 1. Build the index (Sentence-BERT; a GPU or Kaggle makes this ~10 min, CPU ~1 h)
python -m judge_sim build-index \
  --judgments ../output/court_judgments/cleaned_judgments.jsonl.gz \
  --statutes  ../output/statutes/all_statutes.csv
#    offline / no Hugging Face access:  add  --embedder tfidf   (~3 min on CPU)

# 2. Train the outcome predictor (~45 s)
python -m judge_sim train-predictor --judgments ../output/court_judgments/cleaned_judgments.jsonl.gz

# 3. Try it
python -m judge_sim simulate --legal-area "Contract Law" --jurisdiction Punjab \
  --plaintiff "ABC Traders" --respondent "XYZ Builders" \
  --facts "The plaintiff supplied construction materials worth PKR 2,500,000 ..." --pdf ruling.pdf

# 4. Serve the API (docs at http://localhost:8000/docs)
python -m judge_sim serve
pytest -q
```

### API (mount with `app.include_router(create_router(), prefix="/api/v1")`)

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/judge-simulation/precedents` | Top-5 precedent cards only (fast path) |
| POST | `/judge-simulation/simulate` | Precedents + statutes + prediction + ruling + citation audit |
| GET | `/judge-simulation/simulations/{id}` | Fetch a stored result |
| GET | `/judge-simulation/simulations/{id}/pdf` | Download the PDF report |
| GET | `/judge-simulation/health` | Corpus size, LLM backend, model metrics |

Request body (FR2.1): `{"facts": "...", "legal_area": "...", "jurisdiction": "...", "plaintiff": "...", "respondent": "...", "top_k": 5}`.
FR2.7 (case history) should be stored by the main backend's PostgreSQL. Pass your own `HistoryStore` to `create_router`.

## Measured on the full PakLex corpus (26 Nov 2026, 4-core CPU, TF-IDF/LSA embedder)

* Index: 8,563 judgments → 155,220 chunks, plus 26,114 statute sections. Built in 3 min.
* Retrieval self-test (judgment's opening as the query, n=200): hit@5 = 0.995, latency p50 186 ms, p95 215 ms. Whole `/simulate` with the template judge takes about 0.2 s.
* Outcome predictor (held-out 20%, n=1,515): accuracy 0.61 against a 0.49 majority baseline, macro-F1 0.41. Allowed and dismissed are learned reasonably (F1 0.62 / 0.67); partly-allowed and remanded are weak (few examples).

The Sentence-BERT index has **not** been built yet, because Hugging Face was unreachable from the build machine. See [BUILD_SBERT_INDEX.md](BUILD_SBERT_INDEX.md) for the Kaggle notebook (`scripts/kaggle_build_sbert_index.ipynb`) and laptop steps. A Sentence-BERT index saves its own copy of the model in `index/sbert_model/`, so serving it works offline. `scripts/check_topics.py` prints the top 5 precedents for the two sample cases to check they are on topic.

## Known limitations

* **Verdict labels are from the appellant/petitioner's side.** "Appeal dismissed" can mean the original plaintiff won at trial. The predictor and the template treat "allowed" as "the claimant wins", which is a simplification. The dataset's `verdict` field is also noisy, and 988 judgments have no usable label.
* **The template judge is a placeholder.** Its reasoning is stitched from precedent holdings. Real legal reasoning needs the fine-tuned LLaMA 3 (`JUDGESIM_LLM_BACKEND=openai`).
* **Key holdings are extractive.** One sentence is picked by holding cues ("it is well settled", "we hold"), overlap with the query and position. Sentences that quote other cases are avoided, since citing them would break BR-5.
* **Coverage depends on the data.** The corpus includes IHC (2,661 judgments), which the scope doc does not list; filter with `courts=` in `HybridIndex.search` if needed. SHC has only 176 judgments. Punjab rent law, for example, is missing from the statutes, so the closest Islamabad and Cantonment rent provisions are returned instead.
