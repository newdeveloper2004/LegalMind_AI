# PakLex — Pakistan Legal NLP Dataset

## Start here for the LegalMind presentation

**`fahad` branch:** this version combines Saad's website and Judge Simulation, Areeb's Contract Intelligence module
and the fine-tuned model. See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for how everything is arranged and how to run it.

The `Saad` branch includes the three-module website, JudgeSim API, reviewed JudgeSim datasets, and the step-900 inference deployment. Follow the [team setup and run guide](docs/TEAM_SETUP.md) to launch on Windows, macOS, or Linux, install Sentence-BERT, or connect the Llama service. The [LegalMind App section](#run-the-legalmind-app) below covers the separate application under `application/`.

## What is PakLex

PakLex is a multi-domain Pakistani legal NLP dataset built for **LegalMind AI**, a
multi-agent legal intelligence platform (contract analysis, judicial simulation and
citizen legal advisory) developed as a Final Year Project at COMSATS University
Islamabad. PakLex is both the fine-tuning corpus for LLaMA 3 8B and the retrieval
corpus that keeps every agent's output grounded in Pakistani law.

This release contains four sub-datasets: court judgments, statutory sections, the Constitution, and a Q&A
sub-dataset built from them.

## Dataset Contents

| Sub-dataset | Unit | Entries | Source |
|---|---|---|---|
| Court judgments | one judgment | 8,563 | Lahore HC (data.lhc.gov.pk), Sindh HC (caselaw.shc.gov.pk), Islamabad HC (mis.ihc.gov.pk), Supreme Court (CommonLII, Hugging Face corpus or local import) |
| Statutory sections | one section / rule / schedule | 27,845 from 975 Acts | Pakistan Code consolidated PDFs (pakistancode.gov.pk) |
| Constitution | one Article / schedule | 280 Articles (326 rows incl. lettered Articles) + Preamble, 6 schedules | Constitute Project JSON or Pakistan Code PDF |
| Q&A pairs | one question + answer, linked to its source | 16,571 (7 types, English + Roman Urdu) | Built from the three sub-datasets above: 9,272 by script, 7,299 by Qwen2.5-14B and kept only if they passed automatic checks and an AI judge |

### Files in this repository

- **Judgments:** `output/court_judgments/cleaned_judgments.jsonl.gz`, compressed because GitHub limits files to
  100 MB. Unzip it before use: `python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('output/court_judgments/cleaned_judgments.jsonl.gz','rb'), open('output/court_judgments/cleaned_judgments.jsonl','wb'))"`
  (or use 7-Zip).
- **Statutes:** `output/statutes/all_statutes.csv`, plus one CSV per category.
- **Constitution:** `output/constitution/`.
- **Q&A:** `output/qa/qa_pairs.jsonl.gz` (unzip the same way as the judgments), plus `output/qa/review_sample.md`
  (100 random pairs for manual review) and `output/logs/qa_validation_report.txt`.
- **Fine-tuning data (Phase 2):** `output/finetune/phase2/` (`train.jsonl` 11,638 / `val.jsonl` 1,384 /
  `test.jsonl` 1,509 chat examples + `_meta.jsonl` files), built by `scripts/09_build_finetune_data.py`.
- **Phase 1 datasets (not PakLex):** `data/external/` holds CUAD v1 and LEDGAR (CC BY 4.0, credited in
  `data/external/README.md`).
- **Guides:** `dataset and finetuning guide/` (PakLex Dataset Guide and LegalMind Fine-tuning Guide, Markdown + PDF)
  and `PakLex Q&A Sub-dataset How It Was Built and Validated.pdf`.
- **Not included:** the raw per-court scraping files, the downloaded Supreme Court parquet file and the Q&A working
  files (prompts, raw model outputs, judge scores), which are too large; they are kept locally.
- **Contract intelligence:** `contract_intel/` contains the local contract-risk analysis API and its setup instructions
  in `contract_intel/RUNBOOK.md`. It uses this repository's PakLex statute CSV and a temporary SQLite database.

## Run the LegalMind App

LegalMind is a web app with two features: **Legal Q&A** (citizen questions answered from Pakistani law, with
sources) and **Judge Simulation** (case facts → a five-part ruling with precedents). It is built from a LangGraph
agent (`legalmind_rag/`), a FastAPI server (`api/main.py`) and a React web app (`web/`), all in the
**[`application/`](application/)** folder.

**Needs:** Windows, Linux or macOS · Python 3.11 · Node.js 18+ · about 4 GB of free disk space. No GPU is needed on
your PC: search runs on the CPU, and the language model runs on a GPU server (see step 4).

```bash
git clone https://github.com/newdeveloper2004/LegalMind_AI.git
cd LegalMind_AI
py -3.11 -m venv .venv
.venv\Scripts\activate                       # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r application/requirements-app.txt
python application/setup_app.py              # one-time download, ~3.4 GB (see below)
.\application\start_app.ps1                  # Windows: builds the web app, starts the server
```

Then open **http://localhost:8000**. On Linux/macOS: `cd application/web && npm install && npm run build && cd ..`,
then `python -m uvicorn api.main:app --port 8000` (inside `application/`).

1. **`application/setup_app.py`** downloads what is too big for this repository, into `application/`:
   - the search indexes (155,755 chunks of statutes, the Constitution and judgments, their bge-m3 embeddings, the
     BM25 index and the precedent cards; ~860 MB) from this repository's
     [GitHub Release `app-v1`](https://github.com/newdeveloper2004/LegalMind_AI/releases/tag/app-v1). If the
     repository is private the script can't fetch it by itself: open that page while signed in to GitHub, download
     `legalmind_rag_index.zip`, put it in `application/`, then run the script again;
   - the query encoder `BAAI/bge-m3` (ONNX, ~2.2 GB) and the reranker
     `onnx-community/bge-reranker-v2-m3-ONNX` (int8, ~560 MB) from Hugging Face.
2. Loading the indexes takes about 15 s when the server starts.
3. **Without a model server** the app runs in demo mode: search, sources and the source viewer work, and answers are
   placeholders.
4. **With the fine-tuned model:** run `notebooks/legalmind_server_kaggle.ipynb` on Kaggle (GPU T4 x2, Internet On),
   with the fine-tuned LoRA adapter `adapter_phase2` added as an input. The adapter is not in this repository; ask the
   team for it. The notebook prints a public URL and an API key; paste both into the app's ⚙ Settings.

## How to Install Dependencies

Use **Python 3.11**. PaddlePaddle has no wheels for Python 3.13+, so OCR will not
install on newer interpreters.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

All dependencies are pinned in `requirements.txt`. Without PaddleOCR the scripts still
run. Scanned PDFs are then recorded as `skipped` in the progress file and processed
on a later run once OCR is installed.

## How to Run — Step by Step

Run from the `PakLex/` folder.

1. **Constitution** (smallest; tests the pipeline)
   ```bash
   python scripts/03_scrape_constitution.py                       # Constitute first, Pakistan Code fallback
   python scripts/03_scrape_constitution.py --source pakistancode # recommended: current text + amendments
   ```
2. **Statutes** (medium size, about 1,000 Acts)
   ```bash
   python scripts/02_scrape_statutes.py --limit 5        # quick test
   python scripts/02_scrape_statutes.py --priority-only  # the 35 priority Acts
   python scripts/02_scrape_statutes.py                  # every Act in the index
   ```
3. **Judgments** (largest; run overnight)
   ```bash
   python scripts/01_scrape_court_judgments.py --courts lhc --years 2023 --limit 20   # test
   python scripts/01_scrape_court_judgments.py                                         # all courts, 2015-2024
   python scripts/01_scrape_court_judgments.py --courts scp --scp-local-dir path/to/downloads
   python scripts/01_scrape_court_judgments.py --courts ihc --no-ocr   # fast pass: scanned PDFs left for later
   ```
   OCR on CPU takes about 6–8 s per page. `--no-ocr` saves text PDFs right away and marks scanned
   ones `skipped`. A later run without the flag OCRs them.
4. **Validate**: `python scripts/04_clean_and_validate.py`
5. **Statistics**: `python scripts/05_generate_statistics.py`
6. **Q&A sub-dataset** (after steps 1–4):
   ```bash
   python scripts/06_build_template_qa.py     # script-made pairs (law lookup, legal issue, laws applied)
   python scripts/07_prepare_qa_sources.py    # prompts for the AI-made types
   # generate + judge on Kaggle's free GPU: notebooks/KAGGLE_GUIDE.md (notebook + notebooks/paklex_qa_runner.py)
   python scripts/08_validate_qa.py           # checks + judge scores -> output/qa/qa_pairs.jsonl
   ```

### Source notes (checked October 2026)

* **Supreme Court / CommonLII**: `commonlii.org` answers automated requests with a
  Cloudflare browser challenge (HTTP 403). The scraper detects this, logs it and moves
  on; it does not try to bypass the challenge. `supremecourt.gov.pk` also returns
  403 "Access Denied". When CommonLII is blocked, the scraper falls back to the open
  Hugging Face corpus
  [`Ibtehaj10/supreme-court-of-pak-judgments`](https://huggingface.co/datasets/Ibtehaj10/supreme-court-of-pak-judgments)
  (MIT licence, about 1,400 full-text judgments taken from the official PDFs; a snapshot
  from mid-2024). Use `--scp-source hf` to go straight to it. You can also import
  judgments you downloaded yourself with `--scp-local-dir`.
* **Lahore High Court**: the listing page shows the latest 50 reported judgments. For
  each `--years` value the scraper also calls the per-year results endpoint that the
  page's own search form uses (about 400 judgments a year, with case number, judge,
  decision date and citations).
* **Sindh High Court**: the portal returns HTTP 406 to the bare
  `Accept: text/html,application/xhtml+xml` header, so the client appends the standard
  `*/*;q=0.8`. Only the latest approved-for-reporting judgments (about 270) are public
  without a login.
* **Islamabad High Court**: `ihc.gov.pk/judgments` returns 404. Judgments come from the
  public JSON service behind `mis.ihc.gov.pk/frmJgmnt.aspx`. Its year filter is the
  **case year**, not the decision year.
* **Pakistan Code**: Act pages embed a PDF rather than HTML text, so sections are
  parsed from the consolidated PDF, including amendment footnotes. The Constitution
  URL in the original spec returns 404; the current page is used. Three priority Acts
  are not on the federal Pakistan Code: West Pakistan Urban Rent Restriction
  Ordinance 1959 (provincial), Consumer Protection Act 2019 (no federal Act of that
  name) and Personal Data Protection Act 2023 (not enacted).
* **Constitute Project**: its JSON is the **2018** text. It does not include the 26th
  (2024) or 27th (2025) Amendments, it has no amendment data, and some clauses are
  missing (e.g. Article 25(3)). The Pakistan Code source is current and fills the
  `amendment_*` columns.

## How to Resume if Interrupted

Every URL each scraper processes is recorded in a progress CSV
(`url, status, timestamp, error_message`), saved every 10 entries:

* judgments: `output/court_judgments/scraping_progress.csv`
* statutes: `output/statutes/scraping_progress.csv`

Re-running a script skips URLs marked `success` and prints
`Resuming from previous session: N URLs already completed`. URLs marked `failed` or
`skipped` are retried. Judgment records already in the JSONL files are never
duplicated.

To restart from scratch, delete the progress CSV and the corresponding output files
(`*_judgments.jsonl`, or `output/statutes/_sections_raw.jsonl`).

## Output Files

| File | Format | Content |
|---|---|---|
| `output/court_judgments/{scp,lhc,shc,ihc}_judgments.jsonl` | JSONL | one judgment per line (fields below) |
| `output/court_judgments/all_judgments.jsonl` | JSONL | all courts combined |
| `output/court_judgments/cleaned_judgments.jsonl` | JSONL | records that passed validation (script 04) |
| `output/statutes/<category>.csv` | CSV | sections by legal area (contract_commercial, criminal_law, civil_procedure, property_tenancy, labour_employment, regulatory, family_law, other) |
| `output/statutes/all_statutes.csv` | CSV | every section |
| `output/statutes/_sections_raw.jsonl` | JSONL | working file for resuming (script 02 rebuilds the CSVs from it) |
| `output/constitution/constitution_articles.csv` | CSV | one row per Article (+ Preamble) |
| `output/constitution/constitution_schedules.csv` | CSV | schedules and the Annex (Objectives Resolution) |
| `data/act_urls.json` | JSON | Act name → Pakistan Code page URL |
| `output/logs/scraping_errors.log` | text | warnings and errors from every script |
| `output/logs/ocr_processing.log` | text | per-page OCR word counts |
| `output/logs/validation_report.txt` | text | script 04 summary |
| `output/logs/invalid_judgments.jsonl`, `invalid_statutes.csv` | | rejected records with reasons |
| `output/logs/failed_acts.txt` | TSV | Acts to retry manually |
| `output/logs/dataset_stats.log` | text | script 05 report |

CSV files are UTF-8 with a BOM (they open correctly in Excel; pandas reads them with
`encoding="utf-8-sig"`). List-valued CSV columns are comma-separated.

**Judgment record**: `judgment_id, court, citation, case_title, year, date_decided,
judges, case_type, legal_area, statutes_cited[], precedents_cited[],
petitioner_arguments, respondent_arguments, court_analysis, verdict, remedy_granted,
full_text, source_url, word_count, language, reported_in, is_scanned_pdf,
subject_keywords[]`

**Statute row**: `section_id, act_name, act_year, section_number, section_title,
section_text, chapter, legal_area, subject_keywords, related_sections, source_url,
last_amended, language, is_active, has_explanation, has_exception, word_count`.
CPC Orders/Rules use numbers like `O39-r1`; schedules use `First Schedule`.

**Article row**: `article_id, article_number, article_title, article_text,
part_number, part_title, chapter_number, chapter_title, amendment_number,
amendment_year, is_fundamental_right, is_directive_principle, related_articles,
subject_keywords, has_been_amended, word_count, source_url`.
Parts follow the Constitution's actual structure (Part I–XII), as printed in the source.

**Q&A record** (`output/qa/qa_pairs.jsonl`): `qa_id, qa_type, agent, question, answer, language, legal_area,
source_type, source_ids[], source_text, citations_in_answer[], generation_method (template | llm), generator_model,
judge_score (1–5, null for law_lookup / laws_applied), label` (`label` = the verdict for contract_analysis,
the court's decision for judicial_reasoning). Every pair keeps the exact `source_text` it was made from.

| Q&A type | Agent | Made by | Pairs |
|---|---|---|---|
| law_lookup: "Which Article covers …?", "What does Section X say?" | general | script | 6,474 |
| citizen_advice: a citizen's problem → what the law says (Roman Urdu for ~30% of prompts) | citizen_advisory | Qwen2.5-14B | 2,554 |
| judicial_reasoning: facts → court's decision and why | judicial_simulation | Qwen2.5-14B | 2,288 |
| laws_applied: statutes and precedents a court relied on | judicial_simulation | script | 1,500 |
| statute_explain: a section or Article in plain words | general | Qwen2.5-14B | 1,491 |
| legal_issue: issue framed by the court → its conclusion (verbatim) | judicial_simulation | script + AI judge | 1,298 |
| contract_analysis: is this clause enforceable, and why | contract_analysis | Qwen2.5-14B | 966 |

How the AI-made pairs were checked (`scripts/08_validate_qa.py`): a pair is deleted if it is broken or cut off,
names a Section/Article that is neither cited nor in its source, states numbers not in the source or question,
is in the wrong language (Urdu script, Hindi words, repetition loops) or has an invalid label, duplicates another
pair, or scores below 4/5 from an AI judge (Qwen2.5-14B, "is the answer fully supported by the source?").
1,623 of 18,194 candidate pairs (9%) were deleted.

**Annotation caveat**: `case_type`, `verdict`, `legal_area`, the argument/analysis
extracts and `remedy_granted` come from keyword and pattern rules. They are useful
weak labels, but they are not gold annotations, so spot-check them before using them
as training targets.

## Dataset Statistics

Final figures from `python scripts/05_generate_statistics.py` after validation
(25 October 2026). The full report is in `output/logs/dataset_stats.log`.

| Sub-dataset | Entries | Words |
|---|---|---|
| Court judgments (2015–2026, plus older Supreme Court cases) | 8,563 | 27,514,752 |
| Statutory sections (975 Acts) | 27,845 | 4,982,262 |
| Constitution (327 Articles incl. Preamble + 6 schedules) | 333 | 58,834 |
| **Corpus total** | **36,741** | **32,555,848** (~288 MB) |
| Q&A pairs (built from the corpus, 22 Nov 2026) | 16,571 | ~1.7 M in questions + answers |
| **All entries** | **53,312** | |

| Court | Judgments |
|---|---|
| Supreme Court of Pakistan | 1,391 |
| Lahore High Court | 4,335 |
| Sindh High Court | 176 |
| Islamabad High Court | 2,661 |

Judgments: 96% English, 4% mixed English/Urdu, 1% Urdu. 79 come from OCR'd scans. The average
judgment is 3,213 words (range 104–76,577). The largest case types are Criminal Matter (31%)
and Constitutional Petition (20%). Statutes: average section length 179 words, 914 sections with an Explanation,
39 with an Exception.

Validation removed 29 judgments (empty or under 100 words after cleaning, or an invalid year)
and 999 statute rows. Most of those rows are leftovers of omitted or repealed sections
(`* * * *]`, "Rep. by A.O., 1937"). A few genuine one-line sections under the 10-word minimum
are also removed.

### Known limitations

* **Scanned judgments not OCR'd (~156):** 46 Lahore and 110 Islamabad judgments are image-only
  scans. OCR on CPU takes about 1–2 minutes per judgment, so they were left out. They are
  marked `skipped` in the progress file, so running
  `python scripts/01_scrape_court_judgments.py --courts lhc,ihc --years 2015-2026` adds them
  later (about 3 hours). Many of the Islamabad scans are 2025–2026 cases, so the most recent
  Islamabad judgments are slightly under-represented.
* **Downloads that failed (45):** 44 Islamabad and 1 Lahore download failed for temporary
  reasons. The same command retries them.
* **Not downloadable (32):** the Islamabad (26) and Sindh (6) servers reject any file path
  containing `&` and redirect to an error page. This is a fault on the court websites.
* **Supreme Court metadata:** records from the Hugging Face corpus often have no case title,
  decision date or judges, and `year` is the case-number year.
* **Statutes:** 35 repealed Acts have no text on Pakistan Code. 7 minor Acts could not be
  parsed (`output/logs/failed_acts.txt`). Three priority Acts are not federal laws or were
  never enacted (see the source notes above).
* **Weak labels:** see the annotation caveat above. About 25% of verdicts are "Other/Unknown".
* **Q&A is synthetic where AI-made:** 7,299 pairs were written by an open model from real legal text and checked
  automatically (rules + AI judge), not by lawyers. The judge is the same model family as the generator, so it may
  be lenient towards its own style. A judgment's answer is case-specific and may have been overturned later.
* **Roman Urdu is thin:** only 1,230 pairs (7%). Qwen2.5-14B wrote poor Roman Urdu (garbled questions, invented
  section numbers, Urdu script), so the judge kept only 12–30% of Roman Urdu outputs versus 92–100% of English ones.
  The Roman Urdu that was kept is correct but sometimes awkwardly worded.
* **Federal law only:** provincial laws (tenancy, consumer protection, most labour law) are not in PakLex, so
  citizen advice on those topics is limited. See `PLAN.md`, PLAN 4.

## Citation

```bibtex
@misc{paklex2026,
  title        = {PakLex: A Multi-Domain Pakistani Legal NLP Dataset},
  author       = {{LegalMind AI Team}},
  year         = {2026},
  institution  = {COMSATS University Islamabad},
  note         = {Final Year Project dataset: court judgments, statutory sections, the
                  Constitution of Pakistan 1973 (collected from public government portals) and a
                  Q&A sub-dataset built from them}
}
```

## Ethical Note

All data in PakLex comes from public government and public legal-information portals:
the Pakistan Code (Ministry of Law and Justice), the public judgment portals of the
Lahore, Sindh and Islamabad High Courts, and, where accessible, CommonLII and the
Constitute Project. No private data is collected. No login-protected area is
accessed, and no access control or anti-bot protection is circumvented. No personal
information is stored beyond what already appears in the published court records.
The scrapers rate-limit themselves (2–4 s between requests, longer pauses every 50
requests) so that these public services are not overloaded. Users of the dataset
should respect the courts' publication terms and should not use PakLex to profile
individuals named in judgments.
