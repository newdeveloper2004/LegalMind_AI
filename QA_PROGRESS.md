# PakLex Q&A sub-dataset: progress log

Last updated: 2026-11-22. **Q&A sub-dataset done: 16,571 pairs in `output/qa/qa_pairs.jsonl`** (section 6a).

This file records everything done so far on **Plan 1 (Q&A pair generation)** from `PLAN.md`, the problems we
hit and how they were fixed, and what comes next. For the base dataset (judgments, statutes, Constitution), see
`PROJECT_CONTEXT.md`.

---

## 1. Goal and ground rules

- **Goal:** build a Q&A dataset (JSONL) from the PakLex corpus, covering 7 question types from simple law
  lookups to case reasoning, in **English and Roman Urdu**.
- **Rules agreed at the start:**
  - Free tools only: no paid API. The laptop can't run an LLM, so we use **Kaggle's free GPUs**.
  - Roman Urdu for about 30% of citizen questions. **No Urdu script.**
  - There's no legal expert on the team, so quality comes from **automatic checks**, an **AI judge**, and
    **template pairs** whose answers are copied word for word from the source.
  - Fine-tuning a model is **not** part of this work.
  - Output format: **JSONL**, one Q&A pair per line.

**Base data used:** 8,563 judgments (`cleaned_judgments.jsonl`), 27,845 statute sections
(`all_statutes.csv`), 327 Constitution articles plus the schedules.

---

## 2. Record format (every Q&A pair)

| Field | Meaning |
|---|---|
| `qa_id` | unique id, e.g. `QA-LOOKUP-000001` |
| `qa_type` | law_lookup, legal_issue, laws_applied, citizen_advice, statute_explain, contract_analysis, judicial_reasoning |
| `agent` | which agent in the app the pair is meant for |
| `question`, `answer` | the pair |
| `language` | English / Roman Urdu |
| `legal_area` | Criminal, Family, Contract, … |
| `source_type`, `source_ids` | statute / constitution / judgment, and which ones |
| `source_text` | the exact text the answer is based on |
| `citations_in_answer` | sections, articles or cases named in the answer |
| `generation_method` | template or AI |
| `generator_model` | the model used (AI pairs only) |
| `judge_score` | 1–5 from the AI judge (filled in during Step 4) |

---

## 3. Step 1: template pairs (done)

**Script:** `scripts/06_build_template_qa.py` (shared helpers in `scripts/utils/qa_common.py`)
**Output:** `output/qa/template_qa.jsonl` and the report `output/logs/template_qa_report.txt`

These pairs are built by rules, with no AI. Every answer fragment is copied from the source, and a check confirms
that it really appears in `source_text`.

| Type | Pairs | What it asks |
|---|---|---|
| law_lookup | 6,474 | "What is section X of Act Y about?", "Which section covers Z?", Constitution articles; 30% include the exact section text |
| laws_applied | 1,500 | "Which laws and precedents did the court apply in case X?" |
| legal_issue | 1,408 | "What was the legal issue in case X and what did the court decide?" |
| **Total** | **9,382** | 8,480 English / 902 Roman Urdu |

By source: statutes 5,216 · judgments 2,908 · Constitution 1,258.
By area (largest first): Criminal 2,170 · Constitutional 1,646 · Civil Procedure 1,022 · Corporate 905 · Contract 846 · Tax 770 · Employment 634.

### How legal_issue pairs are found
The script finds three kinds of sentence in each judgment:
1. **The issue:** "The question for determination is whether…", "Issue No. 1", framed issue lists
   ("(i) Whether …? OPP").
2. **The conclusion:** "We hold…", "answered in the negative", "for the foregoing reasons…".
3. **The final order:** "the appeal is dismissed / allowed…".

How the 1,408 answers were built: stated issue + conclusion 792 · final order (single-issue judgments) 487 ·
framed issue / question of law 129.

### Problems found in the extracted cases, and the fixes
legal_issue went from **855 → 1,408 pairs**, and the bad matches were filtered out:

| Problem | Fix |
|---|---|
| Issues taken from *cited* cases ("the question before the Supreme Court in X's case was…") | Filter for "supra", "'s case", "in the case of", reporter citations, "before the … Bench was" |
| Statute illustrations treated as issues ("whether A is guilty…") | Illustration and party-letter filter |
| Quoted statute text ("(6) Where a question arises…") | Statutory-wording filter plus a check for text inside quotation marks |
| Questions put to an accused ("Whether you are Muslim?") | Reject second person (you/your) |
| Conclusions taken from quoted text or from petition prayers ("Hon'ble Court may…") | Quote and prayer filters |
| "Consequently" used in the story of the case, not as the ruling | Only capitalised, sentence-start forms count |
| Sentences cut at abbreviations ("Addl.", "W.P.", "Crl.A.") or at years ("2019.") | New abbreviation-aware sentence splitter |
| Truncated final orders ("on the following terms:-") | Rejected |
| Single-issue judgments with no "we hold" sentence | Use the court's final order as the answer |

**Known limit:** in judgments with several issues, about **1 in 3** legal_issue pairs may pair an issue with the
wrong conclusion. These are marked "needs review", and the AI judge (Step 4) will score them; we keep only those
scoring 4 or 5 (expected to be about 900–1,000 clean pairs).

Other fixes: precedent lists were capped at 6 while answers listed up to 12 (now 12); Python `hash()` made output
change between runs (replaced with `zlib.crc32`, so output is now identical every run).

---

## 4. Step 2: prompts for the AI types (done)

**Script:** `scripts/07_prepare_qa_sources.py`
**Output:** `output/qa/prompts.jsonl` (8,812 prompts), `output/qa/prompts_pilot.jsonl` (50-prompt sample),
and the report `output/logs/qa_prompts_report.txt`

Each prompt holds the source text plus instructions, and asks the model to return JSON with a question and an
answer. Targets for types 4–7 were raised because legal_issue (type 2) gives fewer pairs.

| Type | Prompts | English | Roman Urdu | Source |
|---|---|---|---|---|
| citizen_advice | 3,500 | 2,399 | 1,101 | statute sections relevant to ordinary people |
| statute_explain | 1,800 | 1,510 | 290 | statute sections and Constitution articles |
| contract_analysis | 1,146 | 1,047 | 99 | Contract, Property, Sale of Goods, … sections; answer gives Enforceable / Not / Partly enforceable |
| judicial_reasoning | 2,366 | 2,366 | 0 | judgments: start (facts) + end (decision); answer gives the outcome and why |
| **Total** | **8,812** | | | 5,881 distinct sources, about 6.9 M input tokens |

Design points:
- **Citizen questions** use area quotas (Criminal 750, Employment 600, Family 450, …) and a relevance score that
  favours sections ordinary people care about. Military law is excluded.
- **Judgments** skip the header (judge names, advocates, dates), use the first 650 + last 550 words, are balanced
  across verdicts and courts (SCP 600 / LHC 1,000 / IHC 700 / SHC 100), and don't reuse judgments already in
  template pairs.
- A shared system prompt tells the model: answer only from the source, cite the provision, and say "consult a
  lawyer" for personal advice.

---

## 5. Step 3: generation on Kaggle (in progress)

### Files
| File | Purpose |
|---|---|
| `notebooks/paklex_qa_runner.py` | does the work: `generate`, `judge`, `compare` |
| `notebooks/qa_generation_kaggle.ipynb` | the Kaggle notebook (SETTINGS cell, then install, run, list outputs) |
| `notebooks/KAGGLE_GUIDE.md` | step-by-step Kaggle instructions plus a troubleshooting table |
| `output/kaggle_upload/` | the 4 files uploaded as the Kaggle dataset `paklex-qa-inputs` |

Runner features: resumes after a crash or time limit (saves every 500 prompts), stops cleanly before Kaggle's 12 h
limit, tolerant JSON parsing, trims prompts that are too long, an AI-judge rubric (1–5) for generated pairs and for
template legal_issue pairs, and a pilot comparison report. It was tested on the laptop with a fake ("dummy")
backend.

### Kaggle setup
- Notebook: `kaggle.com/code/fahadirshad007/notebook4c62626e80`
- GPU **T4 x2** (2 × 16 GB, Turing; no bfloat16 or FlashAttention 2, so we use fp16 and 4-bit AWQ models)
- Internet **On**, dataset `paklex-qa-inputs` attached, about 30 free GPU-hours per week

### Problems on Kaggle, and the fixes
| Problem | Fix |
|---|---|
| Version #1 cancelled: Internet was off | Turned Internet on |
| Background ("Save & Run All") runs waited a long time in the GPU queue | Ran the pilot **interactively** instead (got a GPU at once) and downloaded the outputs by hand |
| `vllm==0.6.3.post1` failed to install: Kaggle now runs Python 3.13 and torch ≥ 2.5, and that vLLM needs torch 2.4 | Install the latest vLLM (`VLLM_VERSION = ""`) → vLLM 0.33.0, torch 2.14, 2 GPUs found |
| Risk that the new vLLM can't use the forced AWQ kernel or CUDA graphs on the old T4 | Runner now lets vLLM choose the AWQ kernel and has a safe "eager" mode; the notebook retries in eager mode on failure (`PAKLEX_EAGER`, `PAKLEX_QUANT`) |

### Pilot result (50 prompts, both models)
Files in `output/qa/pilot/`: `pilot_report.txt`, `pilot_report_side_by_side.md`, `pilot_qwen14.jsonl`,
`pilot_llama8.jsonl`.

| | Qwen2.5-14B (AWQ) | Llama-3.1-8B (AWQ) |
|---|---|---|
| Valid JSON output | **98%** | 86% |
| Answer cites the correct provision | **86%** | 67% |
| Contract verdict label valid | **100%** | 77% |
| Judgment decision matches our rule verdict | **62%** | 38% |
| Language correct | 73% | 81% |

What we saw when reading the answers:
- **English:** both are good. Qwen is shorter, more accurate and stays inside the source. Llama is wordier,
  sometimes puts the law text in the question, and often gives contract answers with no reasoning.
- **Judgment summaries:** both find the right court, outcome, laws and precedents. Qwen is a bit tighter.
- **Roman Urdu:** both are weak. Qwen sometimes switched to **Urdu script** (2 of 50) and wrote some garbled
  questions. Llama writes **Hindi-style** words (anusaar, vichar, vyakti, karyakal), not Pakistani Roman Urdu.
- **Repetition loops:** once each (Qwen "apna liye apna liye…", Llama repeating a sentence 5 times).

**Decision: use Qwen2.5-14B** for the full run, after fixing the prompts.

---

### Fixes after the pilot (done 2026-11-15)
| Fix | Where |
|---|---|
| New Roman Urdu instructions: Latin letters only, Pakistani Urdu words to use, Hindi words to avoid, a style sample. The old example sentence was removed because the models copied it | `07_prepare_qa_sources.py` (`LANG`) |
| Contract answers must give the verdict plus at least 3 sentences of reasoning | `07` contract prompt |
| Automatic checks on every generated pair: invalid JSON, empty, cut off, Urdu script, wrong language, 2+ Hindi words, repetition loop, missing or invalid label, contract answer under 35 words, provision not cited | runner `quality_problems()` |
| A pair that fails any check is **generated again once** with another seed, and the better try is kept (`attempts`, `first_try_problems` fields; `--no-retry` turns it off) | runner `run_items(retry=True)` |
| `repetition_penalty` raised from 1.05 to 1.1 | runner |
| The JSON reader accepts line breaks inside strings | runner `parse_json` |
| The language check counted the English word "to" as Roman Urdu, so it wrongly failed English answers. Qwen's real "language correct" rate was **96%**, not 73% | runner `ROMAN_MARKERS` |
| The pilot runs Qwen only | notebook `PILOT_MODELS` |

Rechecking the old pilot outputs with the new checks: Qwen passes 88% (problems: 5 missing citation, 2 Urdu script,
1 JSON); Llama passes 54%. The retry should fix most of Qwen's failures.

## 6. Next steps

1. ~~Fix the prompts and runner~~ (done, see above).
2. ~~Qwen-only pilot rerun~~ (skipped: the runner's checks + retry now catch the pilot's problems).
3. **Full generation (running since 2026-11-21):** dataset Version 2 (prompts uploaded gzipped, Kaggle unpacks
   them), notebook Version 4, `MODE = "generate"`, `MODEL = "qwen14"`, Save & Run All. ~0.65 prompts/s, so
   ~4–5 h for 8,812 prompts.
4. **Judge run:** `MODE = "judge"` scores every generated pair and the 1,408 template legal_issue pairs (1–5).
5. **Step 4:** `scripts/08_validate_qa.py` (**written and tested 2026-11-21**) combines rule checks with judge
   scores and writes `output/qa/qa_pairs.jsonl`, `output/qa/review_sample.md` (100 pairs for the team to read),
   `output/logs/qa_validation_report.txt` and `output/logs/invalid_qa.jsonl`. Rules: broken/empty/short/cut off;
   unknown Section/Article; numbers not in the source or question; low word overlap with the source (English);
   wrong language / Urdu script / Hindi words / repetition / bad label; duplicates; judge score < 4.
6. **Step 5:** statistics (Q&A block in script 05) and README / PROJECT_CONTEXT updates.

## 6a. Results (2026-11-22)

**Generation** (Kaggle notebook Version 4, Qwen2.5-14B-AWQ on T4 x2): 8,812 prompts in 6 h 3 min. About 10% of pairs
failed a check on the first try and were regenerated once; about half of those were fixed. Statute-explain prompts
looked worse (~60% retried) only because the citation check wanted "Section X" in the answer while the question
already named it; the check now accepts either.

**Judge** (Version 5): 10,210 items in 4 h 54 min. Generated pairs: 86% scored ≥ 4 (5: 6,175 · 4: 1,379 · 3: 340 ·
2: 901 · 1: 6). Template legal_issue pairs: 92% scored ≥ 4, better than the ~2/3 expected.

| | English kept | Roman Urdu kept |
|---|---|---|
| citizen_advice | 98% | 25% |
| statute_explain | 100% | 30% |
| contract_analysis | 92% | 12% |
| judicial_reasoning | 100% | (none) |

The judge's Roman Urdu rejections were checked by reading samples: they are real problems (garbled questions,
"Section 462L"-type invented sections, "do sau lack rupees"). Kept Roman Urdu is correct but sometimes awkward.

**Step 4** (`08_validate_qa.py`): 18,194 candidates → **16,571 kept**, 1,623 deleted (judge < 4: 1,181 ·
no citation: 229 · number not in source: 142, mostly precedent citations the model could not have seen ·
invalid label: 37 · Urdu script: 15 · duplicates: 11 · JSON: 9 · unknown provision: 4). Tuning done on the real
output: the word-overlap rule was switched off (rejected pairs at 0.05–0.2 overlap were good paraphrases), and
hyphenated provisions (249-A, 489-F) now match the source.

**Final:** English 15,341 · Roman Urdu 1,230; template 9,272 · llm 7,299; statute 10,008 · judgment 5,086 ·
constitution 1,477 sources. Script 05 prints a "SUB-DATASET 4" block. **Left:** the team reads
`output/qa/review_sample.md`.

### Optional, after the Q&A is done
Not needed for a complete dataset; details, effort and gain are in `PLAN.md`, PLAN 4:
- OCR the ~156 leftover scanned judgments + retry 45 failed downloads (~3 h).
- Improve the rule-based labels (unknown verdicts, missing SCP metadata, citation noise).
- Scrape provincial laws (tenancy, family, labour) for better citizen advice.
- Fix the thin priority Acts (Specific Relief, MFLO, Family Courts, Dissolution of Muslim Marriages).

---

## 7. Commands (from the `PakLex` folder)

```powershell
# rebuild template pairs, then prompts (always rerun 07 after changing 06)
.\.venv\Scripts\python.exe scripts\06_build_template_qa.py
.\.venv\Scripts\python.exe scripts\07_prepare_qa_sources.py

# test the runner on the laptop without a GPU
.\.venv\Scripts\python.exe notebooks\paklex_qa_runner.py generate --backend dummy --prompts output\qa\prompts_pilot.jsonl --out test_gen.jsonl
```

After changing 06, 07 or the runner, copy the new files into `output/kaggle_upload/` and make a new version of
the `paklex-qa-inputs` dataset on Kaggle.
