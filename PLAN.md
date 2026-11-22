# PakLex — Future Plans

> Saved plan for future work. To start, open Claude Code in `E:\FYP Work\pak lex dataset` and say:
> *"Read PakLex/PROJECT_CONTEXT.md and PakLex/PLAN.md, then start Plan 1, Step 1."*
> Status of the existing dataset is in `PROJECT_CONTEXT.md`. This file covers **what to do next**.

Created: 2026-10-25

---

## Where things stand

| Sub-dataset | Status | Entries |
|---|---|---|
| 1. Court judgments | ✅ done | 8,563 |
| 2. Statutory sections | ✅ done | 27,845 (975 Acts) |
| 3. Constitution | ✅ done | 333 |
| **4. Q&A pairs** | ✅ **done (2026-11-22)** | **16,571** (target ~15,000) in `output/qa/qa_pairs.jsonl` |

### What's left to call PakLex complete
1. ~~Kaggle generation → judge run → `08_validate_qa.py` → `output/qa/qa_pairs.jsonl`~~ ✅
2. The team reads the 100-pair `output/qa/review_sample.md` against the sources. ⏳
3. ~~Step 5: Q&A block in `05_generate_statistics.py`, README / PROJECT_CONTEXT / QA_PROGRESS updated~~ ✅

Everything in **PLAN 4** below is optional: the dataset is complete without it.

> Actual Step 1 counts: law_lookup 6,474 · legal_issue **1,408** (revised from 855; still below the 3,000–5,000
> hoped for, and only ~2/3 are clean matches) · laws_applied 1,500. Details in `PROJECT_CONTEXT.md` section 5a.

Decisions already made by the user:
- **Free tools only**: no paid API. The laptop (i7 CPU, 16 GB, no NVIDIA GPU) can't run an LLM, so use Kaggle's free GPU.
- **Languages:** English + Roman Urdu (~30% of citizen questions in Roman Urdu). No Urdu script.
- **No legal expert** to check answers, so quality comes from automatic checks + template pairs that are correct by design.
- **Fine-tuning is NOT part of this work right now.** The goal is only to *create* the Q&A sub-dataset.
- **Format:** JSONL (see Plan 3 for why).

---

## PLAN 1 — Build the Q&A sub-dataset (main plan)

### Golden rule
Every Q&A pair is made **from one specific piece of PakLex** (a statute section, a Constitution
Article or a judgment). It keeps a link to that source (`source_ids` + `source_text`) and is
**deleted if the answer doesn't match the source**. Nothing invented.

### What it will contain (~15,000 pairs)

Statutes/Constitution answer **"What does the law say?"**. Judgments answer **"How do courts apply it?"**.
Judgments get a big share (~40%) because they hold real legal questions written by judges.

| # | Type | Example | Source | Made by | Target |
|---|---|---|---|---|---|
| 1 | Law lookup | "Which Article guarantees the right to education?" → 25A | Constitution / statutes | Script (no AI) | ~4,000 |
| 2 | **Legal issue → court's answer** | "The question for determination is whether…" → court's reasoning | Judgments | **Script (no AI)** | ~3,000–5,000 |
| 3 | Laws/precedents applied | "Which sections did the court rely on in case X?" | Judgments (`statutes_cited`, `precedents_cited`) | Script | ~1,000 |
| 4 | Citizen advice | "Mera landlord deposit wapis nahi kar raha, kya karun?" | Statutes (tenancy, family, labour, consumer, criminal) | AI | ~3,000 |
| 5 | Section explained simply | "What does Section 73 of the Contract Act mean?" | Statutes | AI | ~1,500 |
| 6 | Contract clause check | "Is this clause legal: 'tenant loses deposit for any delay'?" | Contract Act, Specific Relief, TPA | AI | ~1,000 |
| 7 | Facts → decision & reasoning | "Based on these facts, what did the court decide and why?" | Judgments (start + end of `full_text`) | AI | ~1,500 |

AI-made types focus on the **32 priority Acts**, the Constitution, and judgments with a clear decision
(skip `verdict = Unknown`, under 300 words, and heavy-OCR records).

### One Q&A record (JSONL) in `PakLex/output/qa/`
```json
{
  "qa_id": "QA-ISSUE-000123",
  "qa_type": "legal_issue",            // law_lookup | legal_issue | laws_applied | citizen_advice | statute_explain | contract_analysis | judicial_reasoning
  "agent": "judicial_simulation",      // citizen_advisory | contract_analysis | judicial_simulation | general
  "question": "...",
  "answer": "...",
  "language": "English",               // English | Roman Urdu
  "legal_area": "Tenancy Law",
  "source_type": "judgment",           // statute | constitution | judgment
  "source_ids": ["LHC-2021-8399"],
  "source_text": "exact text the answer is based on",
  "citations_in_answer": ["Section 13, Punjab Rented Premises Act 2009"],
  "generation_method": "template",     // template | pattern | llm
  "generator_model": "",
  "judge_score": null                  // 1–5, AI-made pairs only
}
```

### Steps

**Step 0: Quick feasibility check (read-only, 10 min).** Count how many judgments contain issue phrases
("the question for determination is", "the moot point", "the sole question", "the point for
consideration", "the questions that arise") to confirm how many type-2 pairs are possible.

**Step 1: Script-made pairs, on the laptop (free, ~1 day)** → `scripts/06_build_template_qa.py`
- Type 1 from Constitution/statute fields (title ↔ number, Part/chapter, fundamental rights, amended/active).
- Type 2: find issue phrases in `full_text` → the question; the court's following reasoning paragraph → the answer.
- Type 3 from `statutes_cited` / `precedents_cited`.
- Several phrasings per fact, so the questions don't all sound alike.
- Correct by design, so these become the **trusted test set**.

**Step 2: Prepare AI instructions, on the laptop** → `scripts/07_prepare_qa_sources.py`
- Pick sources, then write one instruction per source, e.g. *"Here is Section 73 of the Contract Act. Write a
  question a common citizen would ask, in Roman Urdu, and answer using ONLY this text. Return JSON."*
- Save as `output/qa/prompts.jsonl` (to upload to Kaggle).

**Step 3: Generate on Kaggle's free GPU (~1–2 weeks of free quota)** → `notebooks/qa_generation_kaggle.ipynb`
- Kaggle gives about 30 free GPU hours a week. Use an open model with vLLM: **Qwen2.5-14B-Instruct (AWQ)** or **Llama-3.1-8B-Instruct**.
- **Pilot first:** 50 instructions on both models, then keep the better one (Roman Urdu quality + correct citations).
- Batches of ~500, saved after each batch, skipping finished ones (so it resumes after a disconnect).
- Why open models and not a free API: no daily limits, and their licences allow using the output for training later.

**Step 4: Automatic quality checks, on the laptop + one Kaggle pass** → `scripts/08_validate_qa.py`

A pair is deleted if:
1. Broken JSON, or an empty or too-short question/answer.
2. A cited section/Article doesn't exist in PakLex or isn't one of its `source_ids`
   (reuse the regexes in `TextCleaner.extract_statutes_cited`).
3. The answer's key legal words don't appear in `source_text` (a sign of invented law).
4. The language is wrong (a Roman Urdu pair needs words like kya/hai/mera/nahi; no Urdu script).
5. It duplicates or near-duplicates another pair.
6. An AI judge score below 4/5 ("is the answer fully supported by the source?").

It writes a report (kept / deleted / reasons). Then the **team reads 100 random pairs** against their sources.

**Step 5: Finish**
- Final file `output/qa/qa_pairs.jsonl` + quality report.
- Add a "SUB-DATASET 4: Q&A" block to `scripts/05_generate_statistics.py`, and update `README.md` and `PROJECT_CONTEXT.md`.
- *(Later, only when fine-tuning starts: split 80/10/10 **by source** so test pairs never share a source with training, and export to LLaMA 3 chat format.)*

### Existing code to reuse
| Need | Reuse |
|---|---|
| Data | `output/court_judgments/cleaned_judgments.jsonl`, `output/statutes/all_statutes.csv`, `output/constitution/*.csv` |
| Legal area | `LegalClassifier.classify_legal_area` (`scripts/utils/classifier.py`) |
| Citation regexes | `TextCleaner.extract_statutes_cited` / `extract_precedents_cited` (`scripts/utils/text_cleaner.py`) |
| Language / keywords | `TextCleaner.detect_language`, `TextCleaner.extract_keywords` |
| Resume support | `ProgressTracker` (`scripts/utils/progress_tracker.py`) |
| Report style | `DataValidator` in `scripts/04_clean_and_validate.py` |

### Verification
- After Step 1: print 3 samples per type; check type-2 questions really are legal questions.
- Pilot (Step 3): run 50 AI pairs through Step 4 and read the deleted ones to confirm the checks catch real problems.
- Final: the quality report counts + 100 pairs read by the team; `05` shows Q&A totals by type, language and agent.

### Honest limits (for the FYP report)
- AI-made pairs are **synthetic**: generated from real law, not written by lawyers, and checked automatically.
- A judgment's answer is case-specific and may have been overturned later. Statutes give the general, current rule.
- The law is as of October 2026. Provincial laws are mostly missing (federal Pakistan Code only).

---

## PLAN 2 — Use judgments more (built into Plan 1)

Why judgments alone aren't enough: they're long (3,200 words on average), their `verdict`/`case_type` labels are
weak rule-based guesses (~25% "Unknown"), they answer "what happened in this case" rather than the general
rule, and some may be outdated or overturned. **Use them for "how courts apply the law"** (types 2, 3 and 7 above),
and statutes for "what the law says". The biggest win is **type 2**: real questions stated by judges, extracted for free by a script.

---

## PLAN 3 — Data format decisions (JSONL vs Excel/CSV)

- **Judgments and Q&A stay in JSONL** (one record per line):
  - Excel cells hold at most 32,767 characters (~5,000 words). Many judgments are longer (up to 76,577 words) and would be silently cut off.
  - List fields (`statutes_cited`, `precedents_cited`) fit naturally in JSON.
  - Commas, quotes and line breaks in legal text break CSV rows easily.
  - It's append-safe: a scraper stopped halfway never damages saved records.
  - Size is about the same as CSV, so storage was not the reason.
- **Statutes and the Constitution stay in CSV** (short rows and simple fields; the spec asked for CSV).
- **JSONL is the standard format for fine-tuning** (Hugging Face `load_dataset("json", ...)`, Unsloth,
  Axolotl, LLaMA-Factory). CSV also works but is worse for long text and chat-style data.
- *(Optional)* **Excel preview for browsing only:** convert JSONL to `.xlsx` with long text cut to a snippet
  and lists joined as text. Never fine-tune from it; the JSONL is the real dataset.

---

## PLAN 4 — Optional improvements (not needed for a complete dataset)

Do these only if there is time. Each is independent. After any of them, re-run scripts 04 and 05 (and 06/07 + the
Q&A pipeline if you want the new data in the Q&A pairs), then update README and PROJECT_CONTEXT.

| # | Task | Effort | Gain |
|---|---|---|---|
| 1 | **Add the remaining ~200 judgments**: 156 scanned PDFs (46 LHC + 110 IHC) that need OCR + 45 failed downloads | ~3 h on the laptop, unattended | +2% judgments; recent IHC cases less under-represented |
| 2 | **Improve weak labels**: SCP records missing title/date/judges, noise in `statutes_cited` (e.g. "Ps Act 2015"), ~25% "Other/Unknown" verdicts, rule-based `case_type`/`legal_area` | 1–3 days of rule work | Cleaner metadata; more judgments usable for judicial_reasoning Q&A |
| 3 | **Provincial laws** (e.g. Punjab Rented Premises Act 2009, Punjab/Sindh family and labour laws) | New scraper for provincial code websites; 3–5 days | Much better citizen advice (tenancy, family, labour are mostly provincial) |
| 4 | **Thin priority Acts**: Specific Relief Act (4 sections), Muslim Family Laws Ordinance (7), Family Courts Act (4), Dissolution of Muslim Marriages Act (5) parsed very few sections | Check the PDFs / parser; ~1 day | Fuller family-law and contract coverage |

### Provincial laws: source survey (checked 2026-11-21)

| Province | Official portal | Format | Effort |
|---|---|---|---|
| Punjab | punjabcode.punjab.gov.pk (Law Dept + PITB) | HTML index (alphabetical/department/year/subject) → one PDF per Act (`/uploads/articles/...pdf`); no login | Low: same model as Pakistan Code, reuse scraper + `pakistan_code_parser.py` |
| KP | kpcode.kp.gov.pk | Same PITB layout: `/homepage/list_all_law`, `/homepage/lawDetails/<id>` → PDF; no login | Low |
| Balochistan | balochistancode.gob.pk | Same PITB layout (`laws_rules.aspx?wise=...`); individual law pages not checked yet | Low–medium |
| Sindh | sindhlaws.gov.pk (Law Dept): gazette PDFs (`Gazette.aspx?pg=ACT`), a separate Sindh Code index (`SindhIndex.aspx`) not checked yet | Often original + separate amendment PDFs, not consolidated; the Sindh Judicial Academy (sja.gos.pk) hosts some consolidated texts | Medium–high |

Still to check: whether the PDFs have a text layer or are scans (OCR), and how many Acts each site has.

**Judgments for provincial law:** mostly not needed. 1,551 of 8,563 existing judgments (18%) already cite a
provincial Act (mostly LHC: Family Courts Act 246, Police Rules 194, Land Revenue Act 134, Punjab Rented Premises
Act 81, Punjab Civil Servants/PEEDA 126, Pre-emption 52, Sindh Rented Premises Ordinance 24). Punjab is well
covered; Sindh is thin (SHC portal limit); KP and Balochistan have none. The Balochistan High Court publishes reported
judgments by judge/year on bhc.gov.pk (a possible new scraper). The Peshawar High Court site returned an empty page
when checked. pakcaselaw.duckdns.org is unofficial: don't use it (README ethics: official public portals only).
Cheap win: add a `jurisdiction` tag to existing judgments from the provincial Acts they cite.

How to do 1: the exact commands and caveats are in `PROJECT_CONTEXT.md`, section 7 (close heavy apps first; a run
was killed once for low memory). Not recoverable: 32 judgments whose file path contains `&` (a court-server fault).

---

## PLAN 5 — Later (not now): fine-tuning LLaMA 3 8B

Only after the Q&A sub-dataset is done. It would need a free/rented GPU (Kaggle/Colab) with
QLoRA (e.g. Unsloth), the 80/10/10 by-source split, and evaluation on the template-made test pairs.
To be planned separately when the user is ready.
