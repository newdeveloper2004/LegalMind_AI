# Running the PakLex Q&A generation on Kaggle

Plan 1, Step 3 (and the AI-judge part of Step 4). You need a Kaggle account with a **verified phone number**
(Settings → Phone verification); without it Kaggle gives no GPU and no internet.

Files:
- `notebooks/qa_generation_kaggle.ipynb`: the notebook you import into Kaggle
- `output/kaggle_upload/`: the 4 files you upload as a dataset (runner, prompts, pilot prompts, template pairs)

If you change script 06 or 07, re-copy the files into `output/kaggle_upload/` and make a new dataset version.

---

## A. One-time setup (about 10 minutes)

1. **Upload the inputs as a dataset.** kaggle.com → *Create* → *New Dataset*
   - Drag in the 4 files from `PakLex\output\kaggle_upload\` (about 83 MB).
   - Title: `paklex-qa-inputs`. Keep it **Private**. Click *Create*.
2. **Import the notebook.** *Create* → *New Notebook* → *File* → *Import Notebook* → choose
   `PakLex\notebooks\qa_generation_kaggle.ipynb`.
3. **Notebook settings** (right panel, "Session options"):
   - *Accelerator*: **GPU T4 x2** (not P100: vLLM does not support it)
   - *Internet*: **On** (to install vLLM and download the model)
   - *Add Input* → *Your Datasets* → `paklex-qa-inputs`

## B. Round 1: pilot (about 30–45 min of GPU)

1. In the SETTINGS cell keep `MODE = "pilot"`.
2. Optional quick check first: run the cells one by one in the interactive session (the install cell and a
   model download take a few minutes). If the install cell fails, see *Problems* below.
3. Click **Save Version** → **Save & Run All (Commit)** → *Save*. It runs in the background; you can close the tab.
4. When it finishes (the bell icon notifies you), open the version → **Output** and download:
   - `pilot_report.txt` (counts per model)
   - `pilot_report_side_by_side.md` (both models' answers next to each other)
   - `pilot_qwen14.jsonl`, `pilot_llama8.jsonl`
5. Put them in `PakLex\output\qa\pilot\` and tell Claude. We pick the model together: Roman Urdu quality and
   whether answers stay inside the source matter more than the counts.

## C. Round 2: full generation (about 4–8 h of GPU)

1. Set `MODE = "generate"` and `MODEL =` the chosen model. Save Version → Save & Run All.
2. It saves after every 500 prompts and stops cleanly after `MAX_HOURS` (10.5 h). If the log ends with
   *"Stopped at the time limit"*:
   - *Add Input* → *Notebook Output Files* → this notebook's latest version, then Save & Run All again.
     The first cell copies the earlier `generations_*.jsonl` into the new run and continues from there.
3. Download `generations_<model>.jsonl` into `PakLex\output\qa\`.

## D. Round 3: judge (about 2–4 h of GPU)

1. Make sure the notebook has the generate run's output as input (step C.2).
2. Set `MODE = "judge"` (keep `MODEL` = the generator, so it finds the right file). Save & Run All.
3. Download `judgments_<judge model>.jsonl` into `PakLex\output\qa\`.
   It holds a 1–5 score + reason for every generated pair **and** every template `legal_issue` pair.

Then, back on the laptop: Step 4 (`scripts/08_validate_qa.py`) combines the rule checks with these scores.

---

## Budget

Kaggle gives about **30 GPU hours a week**. Estimate: pilot ~1 h, generation ~4–8 h, judge ~2–4 h, so the whole run
fits in one week's quota. Your remaining quota is shown on your profile under *Settings → Quotas*.

## Problems

| Symptom | Fix |
|---|---|
| Install cell fails, or `import vllm` errors | The notebook now defaults to `VLLM_VERSION = ""` (latest), because Kaggle's image moved to Python 3.13 and torch 2.5+, so `vllm==0.6.3.post1` (which needs torch 2.4) can't install. If the latest version also fails, copy the error to Claude |
| `CUDA out of memory` while loading | Make sure the accelerator is **T4 x2**, not a single GPU. For Qwen-14B you can also lower `--max-model-len` in the runner |
| `401` / `gated repo` when downloading Llama | Accept the Llama 3.1 licence on huggingface.co, create a read token, add it in the notebook under *Add-ons → Secrets* as `HF_TOKEN` |
| "Add the paklex-qa-inputs dataset as input" | The dataset is not attached: *Add Input* → *Your Datasets* |
| Session ended and the files are gone | You ran interactively. Use **Save & Run All (Commit)**; only committed versions keep `/kaggle/working` |
| Output looks wrong in the pilot | Don't start the full run; send the side-by-side file to Claude to adjust the prompts |

## Testing without a GPU (on the laptop)

```powershell
cd "E:\FYP Work\pak lex dataset\PakLex"
.\.venv\Scripts\python.exe notebooks\paklex_qa_runner.py generate --backend dummy --prompts output\qa\prompts_pilot.jsonl --out test_gen.jsonl
```
The dummy backend returns fake answers, to test resuming, parsing and reports.
