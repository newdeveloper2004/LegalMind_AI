# LegalMind team setup

Use the `Saad` branch of `newdeveloper2004/LegalMind_AI`. Start at the repository root. The presentation frontend lives in `web/` and `serve_presentation.py` serves it alongside the JudgeSim API. The earlier LegalMind App lives in `application/` and has its own setup instructions. [Earlier application setup](../README.md#run-the-legalmind-app)

| Module | What the website runs | Entry points |
| --- | --- | --- |
| Dataset Preparation | PakLex corpus and dataset preparation overview using checked-in data summaries | `web/src/pages/DatasetPage.tsx`, `scripts/`, `output/` |
| Judge Simulation | Live precedent and statute retrieval, outcome estimate, five-section ruling, citation audit and PDF | `web/src/LiveSimulation.tsx`, `judge-simulation/judge_sim/`, `serve_presentation.py` |
| Contract Intelligence | Interactive demo using saved contract examples | `web/src/pages/ContractPage.tsx`, `web/src/presentationData.json` |

## 1. Run the presentation on your machine

Install Git, Python 3.11 or 3.12 and Node.js 22 with npm. The Windows examples use PowerShell 7. Allow several GB of free space for Python packages, the corpus and the search index. The laptop can run retrieval and the rule-based judge on CPU. A hosted Llama endpoint handles model generation separately.

### Windows PowerShell

```powershell
git clone --branch Saad --single-branch https://github.com/newdeveloper2004/LegalMind_AI.git
cd LegalMind_AI
py -3.11 -m venv .venv-judge
.\.venv-judge\Scripts\python.exe -m pip install -r judge-simulation/requirements.txt
Push-Location web
npm.cmd ci
npm.cmd run build -- --configLoader runner
Pop-Location
.\.venv-judge\Scripts\python.exe serve_presentation.py
```

### macOS or Linux

```sh
git clone --branch Saad --single-branch https://github.com/newdeveloper2004/LegalMind_AI.git
cd LegalMind_AI
python3.11 -m venv .venv-judge
.venv-judge/bin/python -m pip install -r judge-simulation/requirements.txt
(cd web && npm ci && npm run build -- --configLoader runner)
.venv-judge/bin/python serve_presentation.py
```

Use the matching Python executable if you installed Python 3.12. Wait for Uvicorn to announce port 4184, then open [the Judge Simulation page](http://127.0.0.1:4184/#simulation). The first run without the Sentence-BERT archive builds the TF-IDF index from the checked-in corpus. That one-time build can take several minutes. Subsequent restarts reuse it. Without a model URL, the launcher generates live template rulings through the same retrieval and PDF pipeline.

For UI-only work, run `npm run dev` from `web/`. Saved sample rulings can be opened from the UI. Use the same-origin launcher above to verify live JudgeSim requests. Rebuild the frontend after editing it.

## 2. Enable the default Sentence-BERT retrieval

Download `sbert_index.zip` from the GitHub release. The same archive is in the Output tab of the team's Kaggle build, notebook version 2. The archive is 489,174,266 bytes and has SHA-256 `7d57c1a20322a41fb2f0fda8f33d044a8646aa3e9f954a7c1c9436da4c78913f`. You can also build the index locally. [GitHub release](https://github.com/newdeveloper2004/LegalMind_AI/releases/tag/judgesim-sbert-v1) · [Kaggle index build](https://www.kaggle.com/code/saadjamil786/notebook07f73a8e2a)

From the repository root:

```powershell
Get-FileHash .\sbert_index.zip -Algorithm SHA256
Expand-Archive .\sbert_index.zip -DestinationPath judge-simulation/artifacts/kaggle-sbert/extracted
```

```sh
shasum -a 256 sbert_index.zip
mkdir -p judge-simulation/artifacts/kaggle-sbert/extracted
unzip sbert_index.zip -d judge-simulation/artifacts/kaggle-sbert/extracted
```

The resulting layout is:

```text
judge-simulation/artifacts/
  kaggle-sbert/extracted/index/index_meta.json
  kaggle-sbert/extracted/index/sbert_model/
  index/index_meta.json                 # generated TF-IDF fallback
  outcome_model.joblib                  # optional classifier
  checkpoint-900/                       # optional inference deployment input
```

Restart the launcher and inspect [JudgeSim health](http://127.0.0.1:4184/api/v1/judge-simulation/health). Expect `retrieval_embedder: "sbert"`, 8,563 judgments, 155,220 chunks and the statute corpus plus active Constitution articles. The launcher adds the checked-in `output/constitution/constitution_articles.csv` to existing indexes at startup. An absent or unreadable SBERT index triggers a TF-IDF fallback and a corresponding startup message. An explicit `--index <directory>` selects exactly that directory and surfaces load errors.

To rebuild Sentence-BERT, run the following from the repository root with the project Python environment active. The initial encoder download requires network access. CPU indexing can take much longer than a GPU run. [Encoder and Apache 2.0 license](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

```sh
python -m pip install -e ./judge-simulation
python -m judge_sim build-index --embedder sbert --judgments output/court_judgments/cleaned_judgments.jsonl.gz --statutes output/statutes/all_statutes.csv --out judge-simulation/artifacts/kaggle-sbert/extracted/index
```

Use the same command with `--embedder tfidf --out judge-simulation/artifacts/index` to rebuild the fallback. JudgeSim combines the active embedding index with BM25, checks a larger candidate pool for issue relevance, and removes duplicate citations and highly similar passages. The list can be empty when none of the candidates pass. The two sample issue filters are targeted heuristics. Other case types use a broader term-overlap check.

The server uses precedent voting when the optional outcome classifier is absent. To train just the small CPU classifier, run `python -m judge_sim train-predictor --judgments output/court_judgments/cleaned_judgments.jsonl.gz --out judge-simulation/artifacts/outcome_model.joblib`. This operation is independent of Llama fine-tuning.

## 3. Connect step 900

For the short teammate launch command, adapter ZIP instructions, and same-machine llama.cpp setup, see [Step 900 for teammates](STEP900_TEAM.md).

Ask the deployment owner for an authorized endpoint URL and API key, or deploy your own using the steps below. The URL ends with `/v1`. Keep the key in the backend process environment. The browser sends the case to the local FastAPI server, which sends the inference request to the model host.

```powershell
$env:JUDGESIM_LLM_API_KEY = Read-Host -MaskInput "Step 900 API key"
$env:JUDGESIM_LLM_MODEL = "legalmind-step900"
.\.venv-judge\Scripts\python.exe serve_presentation.py --model-base-url https://YOUR-ENDPOINT/v1 --grounded-rulings --compact-rulings
```

```sh
printf 'Step 900 API key: '
stty -echo
IFS= read -r JUDGESIM_LLM_API_KEY
stty echo
printf '\n'
export JUDGESIM_LLM_API_KEY
export JUDGESIM_LLM_MODEL=legalmind-step900
.venv-judge/bin/python serve_presentation.py --model-base-url https://YOUR-ENDPOINT/v1 --grounded-rulings --compact-rulings
```

`--grounded-rulings` uses the structured response format supported by the Modal llama.cpp CUDA server. `--compact-rulings` caps the response budget and shortens evidence excerpts. Use the regular prompt for a server that lacks the required structured response support. Check the backend shown on the website and in the health response. Health verifies local pipeline configuration. Submit a test case to verify remote authentication and actual model inference.

### Deploy the existing adapter on Modal L4

1. Obtain the team's original `checkpoint-900` from the fine-tune package or the team member who holds the original training output. The SHA-256 of the verified `adapter_model.safetensors` is `ae24d026329cb2a6ec54af50d9bdd84ec94e4a962064b6ed5f733682d40cc7b3`. Put the five files listed below in `judge-simulation/artifacts/checkpoint-900/`. This is the existing adapter, so this deployment performs inference only.
2. From the repository root, activate the Python environment and run `python -m pip install modal`, then `modal setup` for your Modal account. In the workspace where you will deploy, create a Modal secret named `legalmind-step900-api` with a random `LEGALMIND_MODEL_KEY` value. Use the same value for the local server's `JUDGESIM_LLM_API_KEY`. [Modal secrets](https://modal.com/docs/guide/secrets)
3. Set `LEGALMIND_MODAL_CUDA=1` and `LEGALMIND_MODAL_GPU=L4` in your shell, then run `modal deploy modal_step900.py`. In PowerShell, use `$env:LEGALMIND_MODAL_CUDA = "1"` and `$env:LEGALMIND_MODAL_GPU = "L4"`. In a POSIX shell, use `export LEGALMIND_MODAL_CUDA=1 LEGALMIND_MODAL_GPU=L4`. The initial image builds llama.cpp's inference environment and prepares the GGUF LoRA. Use the `serve_cuda` URL printed by Modal and append `/v1`.
4. After testing, run `modal container list`, find the container under `legalmind-step900-cuda`, then run `modal container stop <container-id>` and list again to verify it stopped. The deployment uses zero minimum workers and one maximum worker. An inference request can start a new worker.

```text
adapter_config.json
adapter_model.safetensors
chat_template.jinja
tokenizer_config.json
tokenizer.json
```

The CUDA deployment loads a quantized Llama 3 8B Instruct GGUF base and applies the step-900 LoRA. The base model, adapter, Modal credentials and prebuilt indexes are managed separately from the Git checkout.

## 4. Verify the website and API

In Judge Simulation, use the two buttons below, then click **Simulate ruling** for each. Check the live backend label, all five ruling headings, applicable law above related judgments, citation audit, and the **Download PDF** link.

| Sample | Expected demo verdict | Main citation | Observed step-900 API time |
| --- | --- | --- | --- |
| Unpaid invoice after title passed | Allowed | Sale of Goods Act 1930, §55 | 22.5 seconds, cold L4 |
| Termination during initial federal probation | Dismissed | Civil Servants Act 1973, §11(1)(i) | 5.8 seconds, warm L4 |

Both checks passed the citation audit and PDF export on the 10 December 2026 test. The contract sample showed zero qualifying judgments and a generic remedy. The employment sample showed two background judgments, one with a weaker factual match. These timings are from one pass. Citation audit checks source membership. Review whether the reasoning and remedy are supported by the source text.

The integrated base path is `/api/v1/judge-simulation`. Interactive schemas are available at [Swagger UI](http://127.0.0.1:4184/docs).

| Method | Path relative to base | Response |
| --- | --- | --- |
| GET | `/health` | Index type, corpus counts and backend |
| POST | `/precedents` | Filtered precedent cards |
| POST | `/simulate` | Ruling, statutes, precedents, timing, citation audit and simulation ID |
| GET | `/simulations/{id}` | Stored result for this server session |
| GET | `/simulations/{id}/pdf` | PDF of the stored result |

Send JSON with `facts`, `legal_area` and `jurisdiction`. Optional fields include `plaintiff`, `respondent` and `top_k`. Simulation history uses process memory, so download PDFs before restarting. To smoke-test the API without waking the GPU, use `/health` or `/precedents`.

In grounded model mode, `ruling.dispositions` contains each separately decided claim, party or proceeding. Entries carry a scoped verdict and remedy, with separate remand destination, deadline and conditions fields when supplied. The website and PDF display the consolidated verdict and each operative remedy. Case-specific order details belong in the case facts if the user wants them considered.

Run the backend tests from the root with the project Python environment active:

```sh
cd judge-simulation
python -m pytest -q
```

Use `npm run build -- --configLoader runner` in `web/` to check the frontend.

## 5. Work with the data

- The checked-in runtime inputs are `output/court_judgments/cleaned_judgments.jsonl.gz` and `output/statutes/all_statutes.csv`. The root README describes sources, cleaning and the dataset build.
- `output/finetune/judgesim/` has the current training (2,901), validation (273) and test (284) JSONL splits, plus metadata files. Read `output/logs/judgesim_data_report.txt` for label counts.
- `scripts/13_build_judgesim_data.py` reconstructs these splits from the upstream ruling and prompt JSONL inputs. The three `scripts/judgesim_reviewed*json` files contain hand-reviewed corrections in their assigned splits. The builder verifies that those examples stay in their original splits. Held-out examples are kept out of training and the builder's precedent pool is drawn from training judgments.
- For exact regeneration, use the team's upstream `rulings_qwen14.jsonl` and `ruling_prompts.jsonl`, then run `python scripts/13_build_judgesim_data.py --rulings PATH_TO_RULINGS --prompts PATH_TO_PROMPTS`. Those intermediate inputs are kept outside Git. The website uses the checked-in corpus files and does not require regeneration or a fine-tune run. [Dataset reference](../README.md) · [Kaggle data-generation guide](../notebooks/KAGGLE_GUIDE.md)
- Step-900 evaluation notebooks, reviewed error rows, the corrected rescore and inputs used for the annotation pilot are in [the research archive](../notebooks/judgesim-research/README.md).

### Facts-and-statutes JudgeSim training split

Use [the rebuilt training split](../output/finetune/judgesim/facts_statutes/train.jsonl) for experiments that ask JudgeSim to decide a case. The messages contain case facts and numbered statutory excerpts as input, plus a JSON target with source numbers, the verdict and the operative remedy. Load only this messages file into a trainer. The legacy Phase 2 mixture uses a different judgment question-answering format.

The companion [metadata](../output/finetune/judgesim/facts_statutes/train_meta.jsonl) contains the original operative passage, source URL, and the verification method. It is for auditing only because it contains the answer. The verification field identifies manually reviewed cases, cases accepted by the original order checks, and cases recovered by the expanded order checks. The recovery pass starts with bail, remands, and cases whose facts identify multiple requests. It records the order pattern used for each recovered example and withholds unresolved dispositions. Orders with unclear outcomes, unresolved statutory references or overlap with held-out judgments are listed in [the withheld file](../output/finetune/judgesim/facts_statutes/withheld.jsonl). The target preserves the supported operative action. Order-only details such as the bond amount, surety count and deadline remain in the audit metadata.

From the repository root with the JudgeSim Python environment active, regenerate the training dataset on CPU.

```sh
python scripts/14_build_judgesim_facts_statutes.py
python scripts/15_append_judgesim_priority_examples.py
```

The [build manifest](../output/finetune/judgesim/facts_statutes/manifest.json) records the verification counts and SHA-256 hashes of the original validation and test files. Those 273 validation and 284 test cases stay in their original files. Use their judgments and case facts for evaluation only. The second command appends the priority review batch. Its annotations in `scripts/judgesim_priority_review.json` identify the original order and statutory text for each example. Both commands run on CPU without calling a model.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `web/dist/index.html` is missing | Run the Vite production build from the root `web/` directory. |
| Port 4184 is occupied | Pass `--port 4185` and use that port in the browser. |
| Health shows TF-IDF | Check the extraction path, the nested `index_meta.json`, and the startup log for missing dependencies or a load error. |
| GPU inference returns 401 or 503 | Check the endpoint URL, key, model alias, Modal logs and workspace GPU availability. Use rule mode or saved samples for a local smoke test. |
| PDF download returns 404 | Generate a new live result in the current server session. Saved sample PDFs are served with the frontend. |
| An issue has few related judgments | Review the citations and extracts. The filters may leave the list empty while applicable law remains available. |

[JudgeSim internals](../judge-simulation/README.md) · [Index build guide](../judge-simulation/BUILD_SBERT_INDEX.md) · [Historical index benchmark](../judge-simulation/SBERT_INDEX_RESULTS.md)

## Integrated Contracts tab

Install the dependencies listed in `contract_intel/requirements.txt` into the same Python environment, then use the presentation launcher above. It mounts the dashboard at `/contract-intel/`. Upload a synthetic PDF from `contract_intel/contracts/raw/` to exercise the local rules and statute lookup. The trained Contract Intelligence weights are optional local files. See the [Contract Intelligence runbook](../contract_intel/RUNBOOK.md) for model setup.
