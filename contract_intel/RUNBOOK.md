# contract_intel runbook (run every command from this folder)

Setup once:  python -m pip install -r requirements.txt     (includes the clause-type classifier runtime)

## A. Local, no GPU
1. Put text-based PDFs in contracts/raw/                      (3 synthetic samples are included)
2. python ingest/run_ingest.py contracts/raw data/clauses     (parse + segment)
3. python ingest/debug_boxes.py contracts/raw/<doc>.pdf data/clauses/<doc>.json   (check boxes in data/debug/)
4. python rules/test_rules.py                                 (must print FAILURES: 0)
5. python pipeline/run.py stage1 <doc_id> [--model models/legalbert_clause_final] [--risk-model models/legalbert_risk] [--statutes <PakLex statutes file>] [--llm selective|all]
   or: python pipeline/run.py all [same options]
   -> reports/<doc>.stage1.json, reports/<doc>.llm_in.jsonl, reports/<doc>/page_N.png
6. python pipeline/run.py merge <doc_id>                      (rules-only report works without the LLM)
7. Start the API to open the local interactive dashboard at `http://127.0.0.1:8000/`. It supports upload, analysis status, recent jobs, clause filters, risk details, available citations, and a document viewer.

## B. LLM stage on Kaggle (signal B)
1. Upload reports/*.llm_in.jsonl as a Kaggle dataset; open assess/assessor_kaggle.ipynb; add your adapter as input; run all cells.
2. Download the matching `.jsonl` result. For CLI analysis, copy it to `reports/` and run `python pipeline/run.py merge <doc_id>`.
3. For an API job, use the dashboard's **Import LLM results** action or upload the matching result file to `POST /contracts/<id>/llm-results`; the API validates clause IDs and refreshes the report stored in SQLite.
Only send contracts to a hosted assessor if you have permission to use that service; redact personal and confidential information first.

## C. Evaluation
1. python pipeline/run.py all --llm all     (queue every clause for the LLM), run section B for those docs, merge
2. python eval/make_gold_template.py 100    -> label eval/gold_set.csv (gold_risk = Critical|Warning|Safe) BEFORE looking at model ratings
3. python eval/run_eval.py                   -> eval/results.md

## Where things come from
- ingest/: PDF parser and clause segmenter
- rules/rules.py: signal A (wording-based issue prompts, including restraint of trade, penalties, court-access restrictions, worker pay/advance concerns, minors, property security, and gift/supply clauses)
- rag/: statute loader + BM25 retrieval (5-section fallback until you pass --statutes)
- models/clause_type.py: LegalBERT clause-type hint (the supplied model is extracted in models/legalbert_clause_final/)
- models/risk_classifier.py: optional LegalBERT risk signal (trained model output goes in models/legalbert_risk/)
- assess/: prompt, tolerant JSON parser, citation validator, Kaggle notebook
- pipeline/run.py: stages and merge (final clause risk uses the most severe available rules, LLM and LegalBERT signals; disagreement -> needs review)
Synthetic samples (contracts/raw/sample_*.pdf) and `contracts/presentation_samples/*.txt` are fabricated test documents, not legal templates. `Resources/test contracts.zip` includes a test answer key, not legal advice. Rule matches are heuristic review prompts, not legal conclusions; the answer key is not a gold-label set and no model-performance claim should be based on these 15 examples. Statute citations are included only when the matching Act/section is available in the local index; provincial and personal-law issues may need review by a qualified Pakistani lawyer.

## D. Local upload API

The FastAPI backend uses PakLex's `output/statutes/all_statutes.csv` by default and stores job state and report JSON in a local SQLite database at `data/contracts.sqlite3`. Uploaded contracts, converted PDFs and generated reports stay on this machine and are ignored by Git.

1. Install the module requirements from this folder:
   `python -m pip install -r requirements.txt`
2. Start the API:
   `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`
3. Upload a text-based PDF, DOCX, or UTF-8 TXT from another PowerShell window:
   `curl.exe -F "file=@contracts\raw\sample_tenancy.pdf" http://127.0.0.1:8000/contracts`
4. Open `http://127.0.0.1:8000/` for the dashboard. It polls the job, shows the latest 20 local reviews, and presents the report when ready. The API also supports polling `GET /contracts/<id>`, listing `GET /contracts`, and retrieving the PDF from `GET /contracts/<id>/document`. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

The first request may take longer while the local PakLex statute index and LegalBERT classifier are loaded. Set `CONTRACT_INTEL_STATUTES` or `CONTRACT_INTEL_DB_PATH` to override the default statute CSV or SQLite path. Uploads are limited to 50 MB. UTF-8 TXT uploads are converted to a paginated PDF locally for analysis and document viewing. Scanned PDFs are rejected with a clear error because OCR is not yet implemented. DOCX conversion requires LibreOffice; if it is not on `PATH`, set `CONTRACT_INTEL_LIBREOFFICE` to the full path of its `soffice` executable. The API runs rules and clause classification locally; LLM assessment remains a separate Kaggle batch step, so reports mark that signal as not run until results are imported.

The trained clause classifier is extracted from `..\..\Resources\legalbert_clause_final.zip` into `models\legalbert_clause_final`. Its weights are intentionally excluded from Git. Install the module requirements in the active environment to load it.

## H. Presentation startup

On this Windows machine, double-click `start_presentation.bat` from the module folder. It starts the dashboard at `http://127.0.0.1:8767/` using a separate local SQLite database at `data/presentation.sqlite3`, leaving the regular `data/contracts.sqlite3` workspace unchanged. Keep the command window open during the presentation.

The 15 fictional UTF-8 TXT examples are in `contracts/presentation_samples/` and can be uploaded individually. The archive's `ANSWER_KEY.md` is not part of the demo upload set. These are smoke-test examples only; rule alerts are review prompts, not legal conclusions or validated model results.

## E. Risk classifier (after labelled contract data is ready)

Prepare separate UTF-8 CSV files for training, validation and test, each with the columns `doc_id,clause_id,text,risk`. Use `Critical`, `Warning` or `Safe` for `risk`, and keep every contract in exactly one split. The held-out test file must not be used to tune labels, prompts or thresholds.

Run:
`python models/train_risk_classifier.py --train data/risk/train.csv --validation data/risk/validation.csv --test data/risk/test.csv`

The script saves the best validation-macro-F1 model and measured test metrics in `models/legalbert_risk/`. This model directory is ignored by Git. Until these files exist, API reports identify the risk-model signal as unavailable rather than substituting the clause-type classifier.

## F. XGBoost risk score (after labelled reports are ready)

Use the same document-disjoint CSV splits as above. Each row needs `doc_id,clause_id,risk`, and each labelled clause must already have a merged report at `reports/<doc_id>.report.json`. The report supplies clause type, rule signals, citations and missing-standard-clause features; labels remain independently supplied.

Run:
`python models/train_xgb_risk_score.py --train data/risk/train.csv --validation data/risk/validation.csv --test data/risk/test.csv`

The workflow saves an XGBoost model, feature vectorizer and validation/test metrics in `models/xgb_risk_score/`. When those artifacts are present, pipeline reports use its probability-based score and include clause-level SHAP factors (raw class-margin contributions), while retaining the transparent rules formula as a comparison. The model is not trained or evaluated until labelled contracts and reports are available.

## G. Clause similarity and contradiction candidates

The pipeline can compare clauses within a contract using local models. Place the Sentence-BERT `sentence-transformers/all-MiniLM-L6-v2` files in `models/sentence_bert/` and an NLI model with a contradiction label (for example `cross-encoder/nli-roberta-base`) in `models/nli_contradiction/`. Inference is configured to load these folders locally only; it does not send contract text to a model host. Without both model folders, reports explicitly set `clause_relations_available` to false.

Reports include high-similarity pairs and potential contradictions for human review, not legal conclusions. Similarity and NLI thresholds have not been calibrated on this project's Pakistani contract corpus; collect pairwise review labels and validate them before relying on these flags.

Focused checks:
`python -m unittest discover -s api/tests`
`python -m unittest discover -s models -p "test_*.py"`
`python -m unittest discover -s pipeline -p "test_*.py"`
`python rules/test_rules.py`
