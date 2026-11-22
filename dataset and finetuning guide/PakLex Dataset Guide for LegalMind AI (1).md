# PakLex Dataset Guide for LegalMind AI

Nov 22, 2026 ·&#32;

## At a glance

PakLex is the Pakistani legal dataset behind LegalMind AI (Module 8). It is complete: **53,312 entries in four sub-datasets**, all from public government portals, and it exceeds every PakLex target in BO-1.

| Sub-dataset | Entries | BO-1 target | Main use in LegalMind |
| --- | --- | --- | --- |
| Court judgments (SCP, LHC, SHC, IHC) | 8,563 | 5,000+ | RAG precedent store (Module 2), knowledge graph, NER/summarisation raw text |
| Statute sections (975 federal Acts) | 27,845 | 80+ statutes | RAG for advisory, contract and compliance answers |
| Constitution of Pakistan 1973 | 333 rows | (part of statutes) | RAG for rights questions, knowledge graph |
| Q&A pairs | 16,571 | 2,000+ | Fine-tuning LLaMA 3 8B (Phase 2), QA models (Module 6), evaluation |

The rule of thumb: **the corpus (judgments, statutes, Constitution) goes into RAG** so answers cite real, retrievable law (BR-5), and **the Q&A pairs go into fine-tuning** so the model learns how to answer like a Pakistani legal assistant. A held-out share of the Q&A pairs is the test set for BO-2 and BO-6. How to fine-tune is covered in a separate document, the LegalMind Fine-tuning Guide; its Phase 2 training files are already built (11,638 training, 1,384 validation and 1,509 test examples from 13,841 English pairs, with Roman Urdu and laws\_applied left out).

## What is in PakLex

The corpus totals 36,741 entries and 32.6 million words (\~288 MB); the Q&A sub-dataset adds 16,571 pairs. All files are UTF-8; CSVs open in Excel and load in pandas with `encoding="utf-8-sig"`.

| Sub-dataset | File | One record = | Key fields |
| --- | --- | --- | --- |
| Judgments | `output/court_judgments/cleaned_judgments.jsonl` (`.gz` on GitHub) | one judgment | `judgment_id, court, citation, case_title, year, date_decided, judges, case_type, legal_area, statutes_cited[], precedents_cited[], petitioner_arguments, respondent_arguments, court_analysis, verdict, remedy_granted, full_text, source_url, word_count, language, is_scanned_pdf, subject_keywords[]` |
| Statutes | `output/statutes/all_statutes.csv` + 8 per-area CSVs | one section, rule or schedule | `section_id, act_name, act_year, section_number, section_title, section_text, chapter, legal_area, related_sections, last_amended, is_active, has_explanation, has_exception, word_count, source_url` |
| Constitution | `output/constitution/constitution_articles.csv`, `constitution_schedules.csv` | one Article or schedule | `article_number, article_title, article_text, part_number, part_title, chapter_number, chapter_title, amendment_number, amendment_year, is_fundamental_right, is_directive_principle, related_articles, has_been_amended` |
| Q&A | `output/qa/qa_pairs.jsonl` (`.gz` on GitHub) | one question–answer pair | `qa_id, qa_type, agent, question, answer, language, legal_area, source_type, source_ids[], source_text, citations_in_answer[], generation_method, judge_score, label` |

**Judgments by court:** Supreme Court 1,391 · Lahore HC 4,335 · Islamabad HC 2,661 · Sindh HC 176. Years 2015–2026 (plus older Supreme Court cases); 96% English; average 3,213 words. Largest case types: Criminal Matter 31%, Constitutional Petition 20%.

**Statutes by area:** Criminal 4,673 · Corporate 3,588 · Civil Procedure 2,285 · Property 2,238 · Contract 1,978 · Constitutional 1,807 · Employment 1,774 · Tax 1,477 · Family 860 · other areas 6,941 (counts before validation). Business-law Acts that Modules 1 and 4 need are present: Companies Act 2017 (515 sections), Income Tax Ordinance 2001 (377), SECP Act 1997 (89), Contract Act 1872 (195), Sale of Goods Act 1930 (66), Partnership Act 1932 (74), LLP Act 2017 (58), Competition Act 2010 (62), Prevention of Electronic Crimes Act 2016 (81).

**Q&A by type:** law\_lookup 6,474 · citizen\_advice 2,554 · judicial\_reasoning 2,288 · laws\_applied 1,500 · statute\_explain 1,491 · legal\_issue 1,298 · contract\_analysis 966. English 15,341, Roman Urdu 1,230.

## How the corpus was built

Five Python scripts (`scripts/01`–`05`) built the corpus between October and November 2026. Every scraper is resumable (a progress CSV records each URL), rate-limited (2–4 s between requests, longer pauses every 50) and never bypasses a login or anti-bot challenge.

| Sub-dataset | Script | Source | How it was collected |
| --- | --- | --- | --- |
| Judgments | `01_scrape_court_judgments.py` | data.lhc.gov.pk, caselaw.shc.gov.pk, mis.ihc.gov.pk; Supreme Court from the open Hugging Face corpus `Ibtehaj10/supreme-court-of-pak-judgments` | Listing and per-year endpoints → PDF download → text extraction (PyMuPDF) → OCR for scans (PaddleOCR, 79 judgments) → cleaning → rule-based labels (case type, verdict, legal area, statutes and precedents cited, argument and analysis extracts) |
| Statutes | `02_scrape_statutes.py` | pakistancode.gov.pk (1,017 Acts indexed) | Each Act's consolidated PDF parsed into sections, CPC Orders/Rules and schedules, with amendment footnotes; legal area assigned by rules |
| Constitution | `03_scrape_constitution.py` | Pakistan Code PDF (current text incl. 26th and 27th Amendments) | One row per Article, Parts I–XII, amendment data, fundamental-right and directive-principle flags |

**Validation (`04_clean_and_validate.py`).** Removed 29 judgments (empty, under 100 words after cleaning, invalid year) and 999 statute rows (mostly leftovers of repealed or omitted sections such as "\* \* \* \*"). Stripped unreadable legacy-font characters from 215 judgments. `05_generate_statistics.py` writes the final counts to `output/logs/dataset_stats.log`.

**Where the real sources differed from the plan.** CommonLII and supremecourt.gov.pk block automated access (HTTP 403), so Supreme Court judgments come from the MIT-licensed Hugging Face corpus. LHC's listing shows only 50 judgments, so the per-year search endpoint was used. SHC publishes only \~270 judgments without login. IHC was added through its public JSON service. Pakistan Code serves PDFs, not HTML, so sections were parsed from PDFs. Constitute Project's text is from 2018, so the Pakistan Code text was used instead.

**Left out.** About 156 scanned judgments not yet OCR'd and 45 failed downloads (recoverable in \~3 hours), 32 judgments the court servers cannot serve (file paths containing `&`), 35 repealed Acts with no text, and 7 Acts whose PDFs could not be parsed.

## How the Q&A sub-dataset was built

The 16,571 pairs were made in four steps between 15 and 22 November 2026; the full method and every count are in the separate document [PakLex Q&A Sub-dataset: How It Was Built and Validated](https://claude.ai/artifact/9r8rAJAyqDBUeWtAmSumxG).

1. **Script-made pairs (no AI), 9,382:** law lookups, laws applied in a case, and legal issues with the court's verbatim conclusion (`scripts/06_build_template_qa.py`).
2. **Prompts, 8,812:** one per source (statute section, Article or judgment excerpt), asking for a question and an answer that uses only that source and cites it (`scripts/07_prepare_qa_sources.py`).
3. **Generation:** Qwen2.5-14B-Instruct (free, open licence) on Kaggle's free T4 GPUs, chosen over Llama-3.1-8B in a 50-prompt pilot; each output auto-checked and regenerated once on failure.
4. **Validation, 18,194 → 16,571 (9% removed):** rule checks (format, real provisions, no invented numbers, language, labels, duplicates) and an AI judge that kept only pairs scoring 4 or 5 out of 5 for being supported by the source (`scripts/08_validate_qa.py`).

Every pair keeps its `source_ids` and exact `source_text`, which is what makes it usable for source-grounded fine-tuning and for checking retrieval. Still to do: the team's read of 100 random pairs (`output/qa/review_sample.md`).

## How each part is used

&#91;embedded content: PakLex data flow into LegalMind · 4 sources, 5 uses\]

The corpus is never fine-tuned on directly: it is chunked and embedded for retrieval (statutes per section, Articles per Article, judgments per \~500-token chunk with court, year, citation and case type as metadata) and parsed into the knowledge graph. The Q&A pairs are never put in the RAG index; 80% train the model, 10% tune it and 10% test it, split by source so no test pair shares a statute or judgment with training.

## Module map

PakLex directly feeds the four agent modules (1, 2, 6, 8) and the knowledge graph (11); the deep-learning modules (3, 4, 5, 7) get raw text and weak labels from it but still need their own annotated data; the marketplace and admin modules (9, 10, 12) use it only lightly.

| Module (owner) | PakLex data and how it is used | Still needed from outside PakLex |
| --- | --- | --- |
| **1. Contract Intelligence** (Fahad) | **RAG:** Contract Act 1872, Sale of Goods, Transfer of Property, Partnership, Specific Relief, Arbitration, Negotiable Instruments sections, so the Risk Assessor cites the law. **Fine-tune:** contract\_analysis pairs (954 English) teach clause → enforceability verdict + reasoning + safer wording. | CUAD (41 clause types) and LEDGAR for Phase 1 fine-tuning and the LegalBERT risk classifier; Pakistan-specific Critical/Warning/Safe risk labels; NER training data |
| **2. Judge Simulation & Precedent Retrieval** (Fahad) | **RAG:** all 8,563 judgments in Pinecone (hybrid SBERT + BM25), with `case_title, year, court, citation` for precedent cards and `court_analysis`/`verdict` for the key holding. **Fine-tune:** judicial\_reasoning (2,288, facts → decision and why) and legal\_issue (1,298). **Outcome classifier:** `verdict` field (weak labels) + judicial\_reasoning `label`. | A five-part ruling format (findings of fact, applicable law, reasoning, verdict, remedy) is not yet in the pairs; outcome labels need cleaning (12.7% Unknown, and rule-based labels often disagree with the judgment text) |
| **3. Document Classifier** (Areeb) | Judgment `case_type` labels for the court-document categories only. | 8,000+ Pakistani contracts and agreements (tenancy, NDA, sale, POA, wills) with category labels; layout images |
| **4. Legal NER & Extraction** (Areeb) | **Silver labels** from judgment metadata: `judges` → JUDGE\_NAME, `court` → COURT\_NAME, `precedents_cited` → CASE\_CITATION, `statutes_cited` → STATUTE\_REFERENCE, `date_decided` → DATE; these strings can be matched back into `full_text` to pre-annotate. | Human-annotated gold set (10,000+ documents planned), relation labels for the GCN |
| **5. Summarisation** (Areeb) | judicial\_reasoning answers (2,288) are short summaries of judgment excerpts; statute\_explain answers (1,491) are plain-language summaries of sections; `court_analysis` extracts. | 4,000+ document–summary pairs, especially contract summaries (2,500+) |
| **6. Legal QA** (Areeb) | **Extractive (BERT-QA, RoBERTa):** convert script-made pairs whose answer appears in `source_text` into question–context–answer-span triples. **Generative (Legal-T5-QA):** citizen\_advice + statute\_explain pairs. **Unanswerable:** pair a question with another source's text. **Test set** for BO-2. | A span-conversion script; check the 5,000-triple target after conversion |
| **7. Sentiment & Bias** (Saad) | Judgment `full_text` as unlabelled sentences; judicial tone analysis per section (`petitioner_arguments`, `court_analysis`). | 8,000+ sentiment-annotated sentences; bias labels |
| **8. PakLex & Training Pipeline** (Fahad) | This dataset; the Q&A pairs for Phase 2 QLoRA; RAGAS test questions with known source documents. | CUAD + LEDGAR for Phase 1 |
| **9. Lawyer Connect: Marketplace** (Saad) | Q&A `legal_area` + questions as test queries for matching a user's issue to a lawyer's practice area; legal-area taxonomy. | Lawyer profiles, reviews, bookings |
| **10. Lawyer Connect: Engagement** (Saad) | citizen\_advice questions as seed data for K-means legal-issue clustering (tenants, employees, contractors). | User activity logs, payments |
| **11. Knowledge Graph** (Fahad) | Nodes: judgments, statute sections, Articles, judges, courts. Edges: `statutes_cited` and `precedents_cited` (cited\_in), `related_sections`, `related_articles`, Constitution amendments (amends), `last_amended`. | Entity resolution of citation strings; more edges to approach the 500,000-node target |
| **12. Notifications & Admin** (Saad) | Statute `last_amended` and Constitution amendment data as the baseline for the Legislation Change Impact Predictor. | Pakistan Gazette monitoring feed |

**Citizen and business advisory agents (Mockups M3 and M4).** The Citizen Legal Q&A assistant uses **RAG** over statute sections and Constitution Articles (fundamental rights, labour, rent, criminal procedure) and is **fine-tuned** on citizen\_advice (2,307 English) and statute\_explain (1,422 English). The Business Compliance Auditor uses **RAG** over Companies Act 2017, SECP Act 1997, Income Tax Ordinance 2001, Sales Tax Act 1990 and Federal Excise Act 2005; there are no compliance-specific Q&A pairs yet, so it relies on RAG plus the general answering behaviour.

## Gaps against the scope and SRS

PakLex exceeds every size target in BO-1, but seven points in the scope and SRS do not match what was built. Each needs either more data or a wording change in the documents.

| # | Scope / SRS says | What PakLex has | What to do |
| --- | --- | --- | --- |
| 1 | PakLex-Synth: 2,000+ Q&A pairs generated with **GPT-4** (CON-2, Module 8 FE-2) | 16,571 pairs; AI-made ones by **Qwen2.5-14B** on Kaggle (free, open licence that allows training use) | Update the scope and SRS wording to Qwen2.5-14B |
| 2 | Q&A **human-validated**, 10% reviewed by a law student (BO-1) | Rule checks + AI judge on all pairs; 100-pair team review pending | Have a law student review \~10% of the AI-made pairs (\~730), or reword BO-1 to "automatically validated, sample human-reviewed" |
| 3 | Compliance audit against **PDPA 2023** (FR4.1, BO problem statement) | No such Act: the Personal Data Protection bill was never enacted, so Pakistan Code has no text | Still not law (pending as of August 2026). Either drop it, or add the draft bill to RAG labelled "proposed, not in force" (about half a day) and use PECA 2016 and ETO 2002 for duties that apply today |
| 4 | **Province selector** applying provincial laws, e.g. Punjab Rented Premises Act 2009 (FR3.1) | Federal law only (plus Islamabad, Karachi and Cantonment rent laws) | Fine-tune now on federal law; later add provincial Acts to RAG with a jurisdiction tag, with no retraining. Punjab first (about 2.5–3 days including Q&A); all four provinces about 6–9 days |
| 5 | Supreme Court from **CommonLII** from 2002 (LI-4, data-gathering approach) | CommonLII blocks automated access; SCP from the Hugging Face corpus; IHC added | Update LI-4 and section 9 wording |
| 6 | **English only** in the initial release (LI-2) | 1,230 Roman Urdu pairs (7%) | Decided: left out of fine-tuning (22 November 2026), kept in the dataset |
| 7 | Training data for Modules 3, 4, 5, 7 (8,000+ classified documents, 10,000+ NER-annotated documents, 4,000+ summaries, 8,000+ sentiment sentences) | Raw text and silver labels only (see Module map) | Plan annotation or other datasets for these modules; PakLex is not enough on its own |

Thin areas worth knowing: Specific Relief Act 1877 parsed only 4 sections, Sales Tax Act 1990 18, and consumer protection has only the Islamabad Consumers Protection Act 1995 (11 sections).

## Limitations and ethics

- **Weak labels.** Judgment `case_type`, `verdict` (12.7% Unknown; in the pilot only 62% of rule-based verdicts matched an AI reading of the judgment), `legal_area` and the argument/analysis extracts come from keyword rules, not human annotation. Spot-check before using them as training targets.
- **Supreme Court metadata.** Hugging Face records often lack case title (156), decision date (133) or judges (354); `year` is the case-number year.
- **Coverage.** Federal law only; law as of October–November 2026 (LI-10); Sindh High Court limited to its \~176 public judgments; about 2% of LHC/IHC judgments (scans) not yet included.
- **Synthetic Q&A.** 7,299 pairs were written by an AI from real legal text and checked automatically, not by lawyers; the judge is the same model family as the generator. A judgment-based answer reflects one case and may have been overturned.
- **Ethics.** All data comes from public government and legal-information portals; no login areas, no bypassed protections, no personal data beyond what courts already publish. Scrapers were rate-limited. PakLex must not be used to profile individuals named in judgments, and every LegalMind output carries the BR-4 disclaimer.
