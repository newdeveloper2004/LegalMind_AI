# LegalMind AI: project guide (`fahad` branch)

This branch combines four pieces of work into one website:

- **Saad's** presentation website and Judge Simulation module.
- **Areeb's** Contract Intelligence module.
- **Fahad's** LegalMind app: the search over Pakistani law and the judge format, built around the fine-tuned model.
- The **fine-tuned Llama 3 8B model**.

This guide covers how the pieces are arranged, how they connect, and how to run them. Detailed setup steps are in
[`docs/TEAM_SETUP.md`](docs/TEAM_SETUP.md).

| Branch | Contents |
|---|---|
| `main` | PakLex dataset, Fahad's LegalMind app (`application/`), Areeb's module (`contract_intel/`) |
| `Saad` | Saad's website and Judge Simulation, unchanged |
| **`fahad`** | `Saad` + `main` (including Areeb's module) + the corrections listed in section 6 |

---

## 1. How the pieces connect

One Python server, `serve_presentation.py` (port **4184**), serves everything on the same address:

```
Browser  http://127.0.0.1:4184
   │
   ├── /                            Saad's website (React, built from web/ into web/dist)
   │     tabs: Overview · Dataset · Judge · Contracts
   │
   ├── /api/v1/judge-simulation/…   Judge Simulation API (judge-simulation/judge_sim)
   │        │  with --legalmind-format:
   │        └─ judge_sim/legalmind_bridge.py
   │              └─ application/legalmind_rag/  law + precedent search (bge-m3, BM25, reranker)
   │                    └─ fine-tuned model server (Kaggle notebook) ── OpenAI-style API at …/v1
   │
   └── /contract-intel/…            Areeb's Contract Intelligence (contract_intel/api/main.py)
            ├─ /contract-intel/            his dashboard, shown inside the Contracts tab
            └─ /contract-intel/contracts   upload → clause rules + statute lookup → risk report
```

- **The website** only talks to its own server.
- **The model** runs on a GPU elsewhere, by default the Kaggle notebook. The server reaches it through an
  `https://…/v1` address and an API key.
- **Contract Intelligence** runs fully on the PC. It does not use the model.

---

## 2. Folder map

```
LegalMind_AI/  (fahad)
├── serve_presentation.py      ★ start here: one server for the website, Judge API and Contract Intelligence
├── PROJECT_GUIDE.md           this file
├── docs/
│   ├── TEAM_SETUP.md          step-by-step setup (sections 1–5; 3b = LegalMind format, 3c = Contract Intelligence)
│   └── STEP900_TEAM.md        Saad's guide to hosting the model with Modal or llama.cpp
│
├── web/                       SAAD: presentation website (React + Vite + TypeScript)
│   └── src/
│       ├── Presentation.tsx   tabs and layout
│       ├── LiveSimulation.tsx Judge tab: case form → /api/v1/judge-simulation/simulate
│       └── pages/
│           ├── ContractPage.tsx   Contracts tab: shows Areeb's dashboard (/contract-intel/)
│           ├── DatasetPage.tsx    Dataset tab
│           └── LandingPage.tsx    Overview tab
│
├── judge-simulation/          SAAD: Judge Simulation backend (Module 2)
│   ├── judge_sim/
│   │   ├── pipeline.py        Saad's own pipeline: precedents → statutes → outcome → ruling → citation audit
│   │   ├── retrieval/         Sentence-BERT / TF-IDF + BM25 search over judgments and statutes
│   │   ├── agents/            judge agent, precedent agent, citation guard
│   │   ├── report/pdf.py      ruling PDF export
│   │   ├── llm/backends.py    model connection (OpenAI-compatible; structured output fixed for vLLM)
│   │   └── legalmind_bridge.py  FAHAD: runs the LegalMind judge format behind Saad's UI (--legalmind-format)
│   ├── artifacts/             (not in Git) search indexes, checkpoint-900 copy
│   └── requirements.txt
│
├── contract_intel/            AREEB: Contract Intelligence and risk analysis (Module 1)
│   ├── api/main.py            FastAPI: upload, jobs (SQLite), reports, document viewer, dashboard
│   ├── web/                   his dashboard (index.html, app.js, styles.css)
│   ├── ingest/                PDF parsing and clause splitting (PyMuPDF)
│   ├── rules/rules.py         28 word-pattern risk rules + 3 missing-clause checks
│   ├── rag/                   statute lookup (BM25 over PakLex statutes)
│   ├── models/                LegalBERT clause type and risk, XGBoost score, clause relations (weights not in Git)
│   ├── assess/                LLM assessment prompt + Kaggle notebook (separate batch step)
│   ├── pipeline/run.py        stages: ingest → rules → models → merge → report
│   ├── contracts/presentation_samples/   15 fictional test contracts
│   ├── RUNBOOK.md             his full instructions
│   └── WHATS_LEFT.txt         his status notes
│
├── application/               FAHAD: original LegalMind app (Legal Q&A + Judge), also its search engine
│   ├── legalmind_rag/         retriever (bge-m3 + FAISS + BM25), reranker, topic map, judge helper, checks
│   ├── api/, web/             the original app's own API and website (still runnable on its own)
│   ├── setup_app.py           downloads search indexes and models into application/
│   └── requirements-app.txt
│
├── notebooks/                 Kaggle notebooks
│   ├── legalmind_finetune_kaggle.ipynb   QLoRA training (Phase 1 + Phase 2)
│   ├── legalmind_eval_kaggle.ipynb       evaluation on the test sets
│   ├── legalmind_server_kaggle.ipynb     ★ model server: vLLM + reranker + public tunnel
│   ├── legalmind_embed_kaggle.ipynb      bge-m3 embeddings for the search index
│   └── judgesim-research/                Saad's step-900 evaluation notebooks
│
├── output/                    PakLex dataset (judgments, statutes, Constitution, Q&A, fine-tuning splits, eval)
├── scripts/                   dataset, fine-tuning data and search-index build scripts (01–17)
├── data/external/             CUAD and LEDGAR (CC BY 4.0) for Phase 1 training
└── modal_step900.py           Saad: deploy the model on Modal (L4 GPU) with llama.cpp
```

---

## 3. The website

| Tab | What you see | Runs on |
|---|---|---|
| **Overview** | Project landing page | static (Saad) |
| **Dataset** | PakLex dataset overview | static (Saad) |
| **Judge** | Type case facts → five-part ruling (findings, law, reasoning, verdict, remedy), related judgments, citation audit, PDF | Saad's Judge API; in `--legalmind-format` the LegalMind judge + fine-tuned model |
| **Contracts** | Areeb's dashboard: upload PDF/DOCX/TXT → risk score, Critical/Warning/Safe clauses, reasons, citations, safer wording, document viewer, recent reviews | Areeb's API (local, no model) |

---

## 4. The model

| | |
|---|---|
| Base | `unsloth/llama-3-8b-Instruct-bnb-4bit` (Llama 3 8B Instruct, 4-bit). Built with Meta Llama 3 |
| Fine-tuning | QLoRA, LoRA rank 16. Phase 1: CUAD + LEDGAR clauses. Phase 2: PakLex Q&A + judge-simulation rulings |
| Final weights | LoRA adapter `adapter_phase2`, identical to `checkpoint-900` (Phase 2 step 900, best val loss 0.530) |
| Adapter hash | `adapter_model.safetensors` SHA-256 `ae24d026329cb2a6ec54af50d9bdd84ec94e4a962064b6ed5f733682d40cc7b3` |
| Size | ≈168 MB weights (≈185 MB with tokenizer files). The base model downloads separately |
| Scores | `output/eval/eval_report.md`: verdict 41.7 % (5 sections 100 %, invented citations 0 %), Q&A token-F1 65.4 %, clause type 77.3 % |

**Where the weights are (not in Git):** the adapter is over GitHub's 100 MB file limit, and the repository is public.
- the Kaggle output of the training notebook `notebookc706e08c6f` (Version 4);
- the team fine-tune package (`LegalMind_Finetune_Package.zip`, `kaggle_outputs/V4_phase2_output.zip`);
- locally at `judge-simulation/artifacts/checkpoint-900/`;
- Saad's `LegalMind_Llama3_Step900_Team.zip`.

**Serving it** (pick one):
1. **Kaggle (used in testing):** `notebooks/legalmind_server_kaggle.ipynb`. Attach the training output as input,
   choose GPU T4 x2 and Internet On, then Run All. After about 10 minutes it prints `LEGALMIND_LLM_URL` (ends in
   `/v1`) and `LEGALMIND_LLM_KEY`.
   - It serves `legalmind` (the fine-tuned adapter), `base` (plain Llama 3) and `/rerank` (bge-reranker on the second GPU).
   - Kaggle stops idle sessions, and each restart prints a new URL and key.
2. **Modal or llama.cpp:** see `docs/STEP900_TEAM.md` (Saad).

---

## 5. Running everything (Windows)

Setup once, from the repository root (Python 3.11 and Node.js 22):

```powershell
py -3.11 -m venv .venv-judge
.\.venv-judge\Scripts\python.exe -m pip install -r judge-simulation/requirements.txt -r application/requirements-app.txt
.\.venv-judge\Scripts\python.exe -m pip install pymupdf rank_bm25 pandas python-multipart "xgboost>=2.1,<4" "shap>=0.46,<1"
.\.venv-judge\Scripts\python.exe application/setup_app.py        # LegalMind search indexes + models (~3.4 GB)
Push-Location web; npm.cmd ci; npm.cmd run build -- --configLoader runner; Pop-Location
```

Optional:
- Saad's Sentence-BERT index: release `judgesim-sbert-v1` → `judge-simulation/artifacts/kaggle-sbert/extracted/`.
- Areeb's LegalBERT clause model → `contract_intel/models/legalbert_clause_final/`.

PyTorch needs Windows Smart App Control turned **off**.

Start the website:

| Mode | Command | Judge tab | Contracts tab |
|---|---|---|---|
| **Full (recommended)** | `$env:JUDGESIM_LLM_API_KEY="<key>"; $env:JUDGESIM_LLM_MODEL="legalmind"`<br>`.\.venv-judge\Scripts\python.exe serve_presentation.py --model-base-url <URL>/v1 --legalmind-format` | Fine-tuned model, LegalMind format, with checks | ✅ |
| Saad's grounded mode | `… serve_presentation.py --model-base-url <URL>/v1 --grounded-rulings` | Strict five-part answer format, hard-coded law for 2 case types | ✅ |
| Saad's step-900 host | `… serve_presentation.py --step900 <URL>/v1` | As above, for llama.cpp | ✅ |
| No model | `… serve_presentation.py` | Rule-based template rulings | ✅ |

Open **http://127.0.0.1:4184**. Startup takes about 1–2 minutes while the search indexes load. The first ruling is
slower while the reranker warms up. Rulings then take about 25–45 s, and contract reviews about 5–10 s.

Each module still runs on its own:
- Areeb: `contract_intel/start_presentation.bat` → port 8767.
- Fahad's original app: `application/start_app.ps1` → port 8000.

---

## 6. What changed in this branch (compared with `Saad`)

| Change | Files |
|---|---|
| LegalMind judge format behind Saad's UI: real law search instead of hard-coded rules, the training prompt, the 9 trained verdicts | `judge-simulation/judge_sim/legalmind_bridge.py`, `serve_presentation.py` (`--legalmind-format`) |
| Ruling checks with up to 2 regenerations: Act and province of cited sections, verdict vs remedy, courts not in the facts removed | `legalmind_bridge.py` |
| Structured output works on vLLM too (`json_schema`) | `judge-simulation/judge_sim/llm/backends.py` |
| Areeb's Contract Intelligence merged from `main` and shown in the Contracts tab | `contract_intel/`, `web/src/pages/ContractPage.tsx`, `serve_presentation.py` |
| Areeb's dashboard uses relative paths, so it works standalone and inside the website | `contract_intel/web/index.html`, `contract_intel/web/app.js` |

---

## 7. Known limitations (December 2026)

- **Judge Simulation:**
  - **Verdicts:** right in 4 of 5 new test cases. Reasoning is sometimes copied from a precedent.
  - **Provincial law:** provincial Acts (for example the Punjab Rented Premises Act 2009) are missing. The statute
    corpus is federal only, from pakistancode.gov.pk. Rent, labour and land cases can therefore get the wrong law;
    the citation audit then shows **Needs review**.
- **Contract Intelligence:** risk comes from 28 hard-coded word patterns. They catch standard wording ("non-compete",
  "penalty", "without any limit") but miss the same problems in everyday wording. An unseen franchise contract got
  3 of 9 problems, and 3 of its 4 Critical problems were missed.
  - The LegalBERT risk model is untrained.
  - The LLM assessment is a separate Kaggle batch step, not connected live.
  - **Planned fix:** check each clause with the fine-tuned model, which was trained on 954 Pakistani
    contract-analysis examples.
- **Legal Q&A** (Fahad's chat) is in `application/` but not yet a tab on this website.
- Everything is legal information for study and demonstration, not legal advice.
