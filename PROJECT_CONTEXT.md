# PakLex — Project Context & Progress Log

> **To resume work:** open Claude Code in `E:\FYP Work\pak lex dataset` and say
> *"Read PakLex/PROJECT_CONTEXT.md and continue."*
> Update the **Current status** and **Next steps** sections whenever something changes.
> **Future work (Q&A sub-dataset, format decisions, optional leftovers) is planned in `PLAN.md`.**

Last updated: **2026-11-22**: **all four sub-datasets ✅ complete.** Q&A: **16,571 pairs** in
`output/qa/qa_pairs.jsonl` (9,272 script-made + 7,299 Qwen2.5-14B, all checked; see section 5a).
Remaining: the team reads `output/qa/review_sample.md` (100 pairs) against the sources.
Optional improvements are listed in section 7 and in `PLAN.md` (PLAN 4).

---

## 1. What this project is

PakLex is a Pakistani legal NLP dataset for the COMSATS Final Year Project **LegalMind AI**,
a multi-agent legal platform (contract analysis, judicial simulation, citizen advisory).
It will be used to fine-tune **LLaMA 3 8B** and as the retrieval corpus.

The original spec asked for **three sub-datasets** (a Q&A sub-dataset comes later, separately):

1. **Court judgments**: Supreme Court, Lahore HC, Sindh HC, Islamabad HC
2. **Statutory sections**: every Act on the official Pakistan Code, one row per section
3. **Constitution of Pakistan 1973**: one row per Article, plus the schedules

The full original spec (build order steps 1–18, record fields, error handling, rate limits,
resumability) was given as a prompt. Everything it asks for is implemented. Where the real
websites differ from the spec, see section 4.

---

## 2. Environment

| Item | Value |
|---|---|
| Project folder | `E:\FYP Work\pak lex dataset\PakLex` (run every script from here) |
| Python | **3.11.9** in `PakLex\.venv` → always use `.\.venv\Scripts\python.exe` |
| OCR | PaddleOCR 2.8.1 + paddlepaddle 2.6.2 (CPU), numpy 1.26.4. Works in the venv |
| Machine | Laptop, i7-8650U (4 cores), 16 GB RAM, Intel UHD 620 (**no NVIDIA GPU**, so OCR is CPU-only) |
| Shell | Windows PowerShell 5.1. Set `$env:PYTHONIOENCODING='utf-8'` before running scripts |

Standard way to run a long job (output goes to a log file):
```powershell
cd "E:\FYP Work\pak lex dataset\PakLex"
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -W ignore scripts\01_scrape_court_judgments.py --courts ihc --years 2015-2026 *> output\logs\run_xxx.txt
```

---

## 3. Build order from the spec: status

| Step | Item | Status |
|---|---|---|
| 1 | `requirements.txt` (pinned, Python 3.11) | ✅ |
| 2 | Folder structure | ✅ |
| 3–8 | `utils/`: `__init__`, `progress_tracker`, `pdf_extractor`, `ocr_processor`, `text_cleaner`, `classifier` (+ extra: `http_client.py`, `pakistan_code_parser.py`) | ✅ |
| 9–10 | `03_scrape_constitution.py`, built and tested | ✅ |
| 11–12 | `02_scrape_statutes.py`, built and tested on 5 Acts | ✅ |
| 13–14 | `01_scrape_court_judgments.py`, built and tested | ✅ |
| 15 | `04_clean_and_validate.py` | ✅ run on the full data (2026-10-25) |
| 16 | `05_generate_statistics.py` | ✅ run on the full data (2026-10-25) |
| 17 | `README.md` | ✅ final statistics tables + "Known limitations" section |
| 18 | Full pipeline at scale | ✅ done (2026-10-25) |

Spec requirements that are all implemented: retry logic per error type (ConnectionError ×3 with
a 10 s wait, Timeout retried with double the timeout, 429 → wait 60 s, 403 → rotate the user agent
once, 404 → skip), 2–4 s delay per request plus a 10–20 s pause every 50 requests to the same domain,
a new session every 500 requests, user agent rotated every 20 requests, progress CSV saved every 10
entries, and the "Resuming from previous session: N URLs already completed" message.

---

## 4. Where the real sources differ from the spec (decisions made)

| Spec said | What actually happens | Why |
|---|---|---|
| SCP from CommonLII | Falls back to the Hugging Face corpus `Ibtehaj10/supreme-court-of-pak-judgments` (MIT, ~1,400 judgments); `data/scp_hf_judgments.parquet` | CommonLII returns a Cloudflare challenge (403) and supremecourt.gov.pk returns 403. Per the spec, 403 is not bypassed |
| LHC listing page | Listing page + per-year results endpoint used by the site's own search form | The listing shows only the latest 50 |
| SHC search | Public listing (~260, filtered to ~177 by year) | Only the latest approved judgments are public without a login. The client appends `*/*;q=0.8` to Accept (otherwise HTTP 406) |
| IHC `ihc.gov.pk/judgments` | Public JSON service behind `mis.ihc.gov.pk/frmJgmnt.aspx` | The spec URL is a 404. The year filter is the **case year** |
| Statutes from HTML sections | Parsed from the consolidated **PDF** on each Act page (incl. amendment footnotes) | Pakistan Code embeds PDFs, not HTML text |
| Constitution: Constitute JSON first | Pakistan Code PDF used (`--source pakistancode`) | Constitute is the 2018 text (no 26th/27th Amendment, missing clauses) |
| Part mapping I–XIV | Parts follow the real Constitution (Parts I–XII) | Parts XIII/XIV in the spec don't exist |
| Validator year range 1947–2025 | 1947 to the current year | 2026 judgments exist and are valid |
| Years 2015–2024 | Judgments scraped for **2015–2026** | More data available |

Three priority Acts are not on federal Pakistan Code: West Pakistan Urban Rent Restriction Ordinance
1959 (provincial), Consumer Protection Act 2019 (no federal Act of that name), Personal Data
Protection Act 2023 (never enacted).

---

## 5. Current status (data collected)

### Constitution ✅ DONE
- `output/constitution/constitution_articles.csv`: 326 rows (Articles 1–280 + lettered Articles + Preamble)
- `output/constitution/constitution_schedules.csv`: 6 schedules + Annex
- 25 fundamental rights, 12 directive principles, 202 Articles with amendment data

### Statutes ✅ DONE
- 975 Acts scraped, 28,844 raw sections → **27,845 after validation** in `output/statutes/all_statutes.csv`
  + 8 category CSVs (999 rows removed: mostly omitted/repealed fragments under 10 words). Area counts below are raw
- Per area: Criminal 4,673 · Corporate 3,588 · Civil Procedure 2,285 · Property 2,238 · Contract 1,978 ·
  Constitutional 1,807 · Employment 1,774 · Tax 1,477 · Family 860 · Evidence 615 · Data Protection 251 ·
  Tenancy 244 · Consumer 113 · Other 6,941
- 35 Acts skipped on purpose (repealed; Pakistan Code shows only a "repealed" notice)
- 7 Acts failed, listed in `output/logs/failed_acts.txt` (3 PDF downloads fail, 4 PDFs with no recognisable
  sections). All minor, none on the priority list. Retried once with OCR (2026-10-25): same result

### Court judgments ✅ DONE

| Court | Raw records | After validation | Notes |
|---|---|---|---|
| Supreme Court (SCP) | 1,414 | 1,391 | HF corpus |
| Lahore HC (LHC) | 4,336 | 4,335 | 2015–2026. 57 OCR'd scans included |
| Sindh HC (SHC) | 177 | 176 | all that's public (16 OCR'd) |
| Islamabad HC (IHC) | 2,665 | 2,661 | 2015–2026 |
| **Total** | **8,592** | **8,563** | `cleaned_judgments.jsonl` (79 from OCR) |

- **OCR pass stopped at 16:58** (Claude Code killed it for low system memory) after 56 of 103 LHC scans.
  The user then **decided not to OCR the rest** (~2% of judgments; OCR on this CPU is slow and
  memory-heavy). Left out, and still recoverable later:
  - 156 scans (46 LHC + 110 IHC) marked `skipped`, plus 45 temporary download failures (44 IHC + 1 LHC)
  - The command in section 7 adds them (about 3 h; close heavy apps first)
- **Not recoverable:** 32 files (26 IHC + 6 SHC) whose path contains `&`. The court servers redirect
  those to an error page.

### Final totals (after validation)
**36,741 entries · 32.6 M words · ~288 MB**: judgments 8,563 (27.5 M words), statute sections 27,845
(5.0 M words), Constitution 333 rows (59 K words). Full report: `output/logs/dataset_stats.log`;
validation: `output/logs/validation_report.txt`.

### 5a. Q&A sub-dataset (PLAN.md, Plan 1) ✅ DONE (2026-11-22)

**Final result:** `output/qa/qa_pairs.jsonl`, **16,571 pairs** (report: `output/logs/qa_validation_report.txt`,
deleted pairs: `output/logs/invalid_qa.jsonl`, 100-pair review sample: `output/qa/review_sample.md`).

| Type | Kept / candidates | Made by |
|---|---|---|
| law_lookup | 6,474 / 6,474 | script |
| citizen_advice | 2,554 / 3,500 | Qwen2.5-14B |
| judicial_reasoning | 2,288 / 2,366 | Qwen2.5-14B |
| laws_applied | 1,500 / 1,500 | script |
| statute_explain | 1,491 / 1,800 | Qwen2.5-14B |
| legal_issue | 1,298 / 1,408 | script, filtered by AI judge |
| contract_analysis | 966 / 1,146 | Qwen2.5-14B |

English 15,341 · Roman Urdu 1,230. Judge (Qwen2.5-14B): 86% of generated and 92% of template legal_issue pairs
scored ≥ 4. English AI pairs kept 92–100%; **Roman Urdu kept only 12–30%** (the judge correctly rejected garbled
questions, invented sections, wrong amounts). How it ran: Kaggle notebook Version 4 = generation (6 h 3 min,
T4 x2), Version 5 = judge (4 h 54 min).

Details of the build steps follow.

**Step 0 (feasibility, 2026-11-15, revised the same day):** the plan's exact issue phrases occur in only 728 of
8,563 judgments, but broader patterns find an issue in **1,732 judgments**, and 698 judgments contain lists of
framed issues / questions of law ("(i) Whether ...? OPP"). The first version of script 06 gave 855 pairs; the
revised one gives **1,408** (from 1,269 judgments) by adding:
1. **Final-order answer** for single-issue judgments with no conclusion sentence (487 pairs): the operative
   disposal ("... is dismissed / are hereby set aside"), signatures and quoted text removed.
2. **Issue lists** (129 pairs): each "Whether ...?" item is matched to where the court takes it up ("Issue No.1",
   "Issues No.1 & 2", "Nos.3 to 5"); the conclusion is searched only up to the next issue's discussion.
3. A **better quote filter** (an unclosed quote mark only counts if it opened < 1,200 chars before; it used to reject
   whole paragraphs) and stricter conclusion rules (no quote marks, petition prayers, mid-sentence starts; "Consequently"
   only at a sentence start).
Still lost: 1,728 list items the court never takes up by number, ~535 multi-issue judgments with no conclusion cue.

**Step 1 done:** `scripts/06_build_template_qa.py` → `output/qa/template_qa.jsonl` (**9,382 pairs**, no AI),
report in `output/logs/template_qa_report.txt` (includes "legal_issue answered by"). Deterministic (`--seed 42`).

| Type | Pairs | Notes |
|---|---|---|
| law_lookup | 6,474 | Constitution 1,258 (every Article: title↔number, Part/Chapter, FR/PoP, amendments, verbatim text ≤350 words) + priority Acts (one heading Q per section, verbatim text for 30%) + 600 sections from other Acts |
| legal_issue | 1,408 | Issue + first ~150 words of reasoning + the court's conclusion (792) or final order (487), or a framed issue + its discussion (129); all verbatim. Answer label says which ("The court concluded:" / "The court's final order:") |
| laws_applied | 1,500 | Statutes matched to known Act names / Constitution Articles, or ≥2 precedents; source_text = snippets around each |

⚠ **legal_issue is verbatim but not always a matching answer.** A read of 14 random pairs: ~9 good, ~5 questionable
(conclusion about another issue in a multi-issue judgment; a narrative sentence picked as the conclusion; an issue from
a cited precedent). Treat legal_issue as "needs review" rather than fully trusted test data; law_lookup and
laws_applied are correct by construction.

- Languages: 7,927 English, 902 Roman Urdu (lookup questions; ~20% of priority-Act and ~40% of Article lookups).
- Integrity checked: every legal_issue answer fragment is verbatim in `source_text`; every listed precedent appears in it.
- Legal-issue filters (reasons are counted in the report): inside quotations, issue belongs to a cited case
  ("supra", "'s case", a reported citation in the sentence), statutory illustrations ("whether A …"), quoted statute
  text ("(6) Where a question arises…"), the next window is just a list of further issues, **no court conclusion
  found within 12,000 chars (861 dropped)**. Scanned/OCR judgments and those under 300 words are skipped.
- Known weak spots: the "reasoning began" window is sometimes facts or a quoted rule rather than reasoning;
  the conclusion is the first conclusion-cue sentence after it, which may address a different issue in a multi-issue
  judgment. Spot-check before using legal_issue as a test set.
- Pre-existing gap noticed: some priority Acts parsed very few sections (Specific Relief Act 4, MFLO 7, Family
  Courts Act 4, Dissolution of Muslim Marriages Act 5), so they're thin in the Q&A as well.

**Step 2 done:** `scripts/07_prepare_qa_sources.py` → `output/qa/prompts.jsonl` (**8,812 prompts** after the
revised script 06 — rerun 07 whenever 06 changes, since type 7 skips judgments used by template pairs; ~7 M input
tokens, longest ~2,100 tokens so a 4k context is enough) + `output/qa/prompts_pilot.jsonl` (50, stratified by type
and language), report in `output/logs/qa_prompts_report.txt`. Deterministic (`--seed 42`; `--scale 0.1` for a test).
Shared helpers moved to `scripts/utils/qa_common.py` (script 06 output verified byte-identical after the move).

| Type | Prompts | Roman Urdu | Sources |
|---|---|---|---|
| citizen_advice | 3,500 | 1,101 | Statute sections ranked by citizen relevance (rights, penalties, wages, rent, family…; govt-machinery and military Acts pushed out) + 19 fundamental-rights Articles; area quotas, each source used ≤3× (rights ≤6×) with a different persona/style |
| statute_explain | 1,800 | 290 | Priority-Act sections spread over Acts + 180 Constitution Articles |
| contract_analysis | 1,146 | 99 | Contract Act, TPA, Sale of Goods, Partnership, Arbitration, NI Act; each section ≤3× with a different intended verdict (valid / not enforceable / needs change) |
| judicial_reasoning | 2,369 | 0 | Known verdict, ≥500 words, not scanned, **not used by any template pair** (keeps the by-source split clean); balanced by court and verdict; first 650 words of the body (header skipped) + last 550 words |

- Targets were raised ~25% over PLAN.md because Step 4 will delete some outputs. Short pools: Consumer Law (16
  usable sections), Tenancy (67), fundamental rights (19), SHC judgments (69); their unused quota moved to
  Criminal/Employment/Property/Contract.
- Each prompt record: `prompt_id, qa_type, agent, language, legal_area, source_type, source_ids, source_text, cite,
  meta, max_tokens, messages[system,user]`. The model must return JSON (`question, answer, citations` + `verdict`
  for type 6, `decision` for type 7) or `{"skip": true}`.
- Statute `legal_area` labels are rule-based and sometimes wrong (e.g. Harassment of Women at Workplace Act tagged
  Tenancy Law), which affects area quotas only.

---

## 6. Changes made during the full run (2026-10-25)

1. **OCR was previously skipped** because earlier runs used a Python without PaddleOCR. The venv
   has it, and it works.
2. **OCR is slow on this CPU** (~6.5–8 s per page; recent IHC judgments are 10–30-page scans,
   so the full run with OCR would have taken 2+ days). Therefore:
   - Added a **`--no-ocr`** flag to `scripts/01_scrape_court_judgments.py`. Scanned PDFs get marked
     `skipped` (message contains "OCR is unavailable"), so a later run without the flag OCRs them.
   - OCR tuned after a benchmark: `enable_mkldnn=True, rec_batch_num=16` in `utils/ocr_processor.py`,
     and page images rendered at **200 dpi** (was 250) in script 01. About 18% faster with the same
     amount of text. `use_angle_cls=True` kept, as the spec asks.
3. Records are never duplicated on rerun: script 01 skips URLs that are already in any `*_judgments.jsonl`
   as well as those marked `success` in the progress CSV.
4. **Legacy-font glyphs**: 215 judgments (mostly SCP) contained Unicode private-use characters
   (U+E000–U+F8FF, unmapped InPage/symbol-font glyphs, not real text). `TextCleaner.clean_judgment_text`
   now strips them (`PRIVATE_USE` in `utils/text_cleaner.py`), and script 04 strips them from records that
   were already saved and recounts `word_count`. Records that were almost entirely glyphs now fail
   the 100-word check (14 extra rejects).
5. **Statute CSV float bug fixed**: script 04 used to re-save `all_statutes.csv` via pandas and turn
   `last_amended` into "2021.0". It now reads every column as text. The CSVs were rebuilt offline from
   `_sections_raw.jsonl` (`StatuteScraper.load_raw()` + `save_categories()`) and re-validated.

---

## 7. Next steps (in order)

The three sub-datasets are **complete**. Everything below is optional.

1. *(Optional)* **Add the remaining ~200 judgments** (156 scans + 45 retries, about 3 h). It resumes, and only
   skipped/failed URLs are processed. Then re-run scripts 04 and 05 and update the README + section 5:
   ```powershell
   .\.venv\Scripts\python.exe -W ignore scripts\01_scrape_court_judgments.py --courts lhc,ihc --years 2015-2026 *> output\logs\run_ocr_pass2.txt
   .\.venv\Scripts\python.exe scripts\04_clean_and_validate.py
   .\.venv\Scripts\python.exe scripts\05_generate_statistics.py
   ```
   ⚠ Script 04 cleans `all_statutes.csv` in place, so running it a second time writes an empty
   `logs/invalid_statutes.csv`. To keep the reject log, rebuild the statute CSVs from `_sections_raw.jsonl`
   first (`StatuteScraper.load_raw()` + `save_categories()` from script 02, no network needed).
   If a scrape is killed before its end, `all_judgments.jsonl` is not rebuilt: call
   `JudgmentScraper.combine()` from script 01 (offline) before running 04.
2. *(Optional)* Quality work (known weak spots seen in samples):
   - SCP records from the HF corpus often lack `case_title` (156), `date_decided` (133), `judges` (354), and
     `year` is the case-number year (e.g. C.P.12/2010 reported as 2013 SCMR 1880).
   - `statutes_cited` has some regex noise (e.g. "Ps Act 2015").
   - `case_type`, `verdict` (~25% "Other/Unknown"), `legal_area` and the argument extracts are rule-based
     weak labels, so spot-check them before using them as training targets.
   - *(Optional)* **Provincial laws** (Punjab Rented Premises Act 2009, provincial family and labour laws): not on
     the federal Pakistan Code; needs a new scraper for provincial code websites. Biggest gain for citizen advice.
   - *(Optional)* **Thin priority Acts**: Specific Relief Act (4 sections), MFLO (7), Family Courts Act (4),
     Dissolution of Muslim Marriages Act (5) parsed very few sections; check their PDFs / the parser.
   - Effort and gain for each are in `PLAN.md`, PLAN 4.
3. **Q&A sub-dataset (in progress):** Steps 0–2 done (section 5a). **Step 3 notebook built (2026-11-15):**
   - `notebooks/paklex_qa_runner.py`: `generate` / `judge` / `compare` commands; vLLM (fp16, AWQ, tensor-parallel
     over T4 x2), batches of 500 appended + fsynced, resumes by id, stops cleanly at `--max-hours`, trims over-long
     sources from the middle, tolerant JSON parsing. `--backend dummy` tests it without a GPU (tested on the laptop:
     resume after a killed run, judge over 1,408 template legal_issue pairs, parsing, truncation).
   - Judge: 1–5 for generated pairs ("answers the question, fully supported by SOURCE", Roman Urdu enforced) and a
     separate rubric for template legal_issue pairs ("does the copied conclusion decide this issue?"). Same model
     family as the generator by default (known self-bias risk; JUDGE_MODEL can differ).
   - `notebooks/qa_generation_kaggle.ipynb`: set MODE = pilot | generate | judge, then Save & Run All (Commit).
   - Upload bundle: `output/kaggle_upload/` (runner + prompts + pilot + template, ~83 MB). Re-copy after changing 06/07.
   - **Not yet tested on a real GPU**: the vLLM version pin (0.6.3.post1) may need changing for Kaggle's current image.
   - **2026-11-21:** pilot done (Qwen chosen), prompts/runner fixed; dataset Version 2 uploaded (prompts gzipped,
     because the browser upload limit is 10 MB; Kaggle unpacks it); full generation started (notebook Version 4,
     ~0.65 prompts/s, ~4–5 h). `scripts/08_validate_qa.py` written and tested on the pilot outputs.
   - **2026-11-22:** generation done (8,812 rows, `output/qa/generations_qwen14.jsonl`), judge done (10,210 scores,
     `output/qa/judgments_qwen14.jsonl`), `08_validate_qa.py` → 16,571 pairs; script 05 has a Q&A block; README updated.
     Validator tuned on the real output: the word-overlap rule is off (it rejected good paraphrases), hyphenated
     provisions (489-F) fixed, statute_explain may cite the provision in the question.
   **Next:** the team reads `output/qa/review_sample.md` and notes problems. Then the Q&A is final.

---

## 8. Key files

| Path | What it is |
|---|---|
| `scripts/01_scrape_court_judgments.py` | Judgments (`--courts`, `--years`, `--limit`, `--scp-source hf`, `--scp-local-dir`, `--progress-file`, `--no-ocr`) |
| `scripts/02_scrape_statutes.py` | Statutes (`--limit`, `--priority-only`). Retries skipped/failed Acts on rerun |
| `scripts/03_scrape_constitution.py` | Constitution (`--source pakistancode` recommended) |
| `scripts/04_clean_and_validate.py` | Validation, writes `cleaned_judgments.jsonl` and `logs/validation_report.txt` |
| `scripts/05_generate_statistics.py` | Writes `logs/dataset_stats.log` |
| `scripts/06_build_template_qa.py` | Script-made Q&A types 1–3 → `output/qa/template_qa.jsonl` (`--seed`, `--samples`) |
| `scripts/07_prepare_qa_sources.py` | AI prompts for types 4–7 → `output/qa/prompts.jsonl` + `prompts_pilot.jsonl` (`--seed`, `--scale`, `--show`) |
| `scripts/08_validate_qa.py` | Step 4: rule checks + judge scores → `output/qa/qa_pairs.jsonl`, `review_sample.md`, `logs/qa_validation_report.txt` |
| `scripts/utils/qa_common.py` | Shared Q&A paths, priority Acts, text normalisation |
| `notebooks/qa_generation_kaggle.ipynb` | Kaggle notebook (MODE = pilot / generate / judge) |
| `notebooks/paklex_qa_runner.py` | Generation / judge / pilot-compare logic used by the notebook (`--backend dummy` for laptop tests) |
| `notebooks/KAGGLE_GUIDE.md` | Step-by-step Kaggle instructions and troubleshooting |
| `output/kaggle_upload/` | The 4 files to upload as the `paklex-qa-inputs` Kaggle dataset |
| `output/court_judgments/scraping_progress.csv` | Judgment progress (url, status, timestamp, error) |
| `output/statutes/scraping_progress.csv` | Statute progress |
| `output/statutes/_sections_raw.jsonl` | Statute working file (the CSVs are rebuilt from it) |
| `output/logs/run_*.txt` | Console logs of each long run |
| `output/logs/scraping_errors.log` | All warnings and errors |
| `data/act_urls.json` | Act name → Pakistan Code URL (1,017 Acts) |
