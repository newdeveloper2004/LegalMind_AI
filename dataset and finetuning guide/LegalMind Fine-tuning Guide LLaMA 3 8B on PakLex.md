# LegalMind Fine-tuning Guide: LLaMA 3 8B on PakLex

Nov 22, 2026

## Summary

Fine-tune LLaMA 3 8B Instruct with QLoRA in two phases: Phase 1 on CUAD and LEDGAR for clause understanding, Phase 2 on about **13,841 English PakLex Q&A pairs** for Pakistan-grounded answering. Every Phase 2 example puts the source text in the prompt, so the model learns to answer from retrieved law, which is exactly how LegalMind will use it with RAG.

- **Teaches:** how to answer a citizen, analyse a clause, reason from case facts to a decision, explain a section, and cite only what it was given (BR-5).
- **Does not teach:** the law itself. Facts come from RAG at answer time; the model is not expected to memorise 27,845 sections.
- **Targets (scope and SRS):** clause classification F1 > 0.88 and citizen Q&A factual accuracy > 85% (BO-2, QUA-2); RAGAS faithfulness > 0.85 and answer relevancy > 0.83 (BO-6, QUA-1); 100% of citations traceable to retrieved documents (QUA-4).
- **Cost:** free. One Kaggle T4 GPU runs Phase 2 in roughly 6 hours (two epochs of about 11.3 million tokens; an estimate, measure it on the first run).

Which PakLex data goes where across all 12 modules is in the companion [PakLex Dataset Guide for LegalMind AI](https://claude.ai/artifact/D3aGT9xBSGmZ5zpZ8iAH7i).

## Base model and the two phases

Start from **`meta-llama/Meta-Llama-3-8B-Instruct`** (the scope's LLaMA 3 8B, in its instruction-tuned form, 8K-token context). It is gated on Hugging Face: accept the Llama 3 licence and store a read token as the Kaggle secret `HF_TOKEN`. Train one LoRA adapter and carry it from Phase 1 into Phase 2.

|  | Phase 1: clause understanding | Phase 2: Pakistani legal answering |
| --- | --- | --- |
| Data | CUAD (510 contracts, 41 clause categories) and LEDGAR (contract provisions, 100 labels in the LexGLUE version); downloaded separately, not part of PakLex | PakLex Q&A pairs (next section) |
| Task | Clause text → clause type; for CUAD also "does this contract contain a X clause, quote it" | Question + sources → grounded answer |
| Size | Sample about 15,000–20,000 examples, balanced across labels | 13,841 pairs + 690 abstention examples (11,638 for training) |
| Serves | Module 1 Clause Extractor, BO-2 clause F1 > 0.88 | Modules 1, 2, 6 and the advisory agents, BO-2 factual accuracy > 85% |
| Learning rate | 2e-4 | 1e-4 (lower, so Phase 1 skills are not overwritten) |

**Avoid forgetting Phase 1.** Mix about 10% Phase 1 examples into the Phase 2 training set (replay). Without it the model can lose clause-classification accuracy while learning Pakistani answering.

**Keep the LegalBERT risk classifier separate.** BO-3 and BR-3 need it as an independent second opinion; it is trained on CUAD plus Pakistan-specific risk labels, never on LLaMA's outputs.

**Building the Phase 1 files** (not yet done; CUAD and LEDGAR still to be downloaded from Hugging Face):

- **LEDGAR:** provision text → provision type. A balanced sample of 8,000–10,000 across the 100 labels.
- **CUAD, clause → type:** each annotated clause → one of the 41 categories (about 6,000 examples). These are the scope's 41 clause types for the Clause Extractor.
- **CUAD, find the clause:** a contract chunk of about 3,000 tokens + "Does this contract contain a non-compete clause? Quote it." → the quoted clause or "No such clause" (about 4,000 examples, including the "No such clause" cases).
- **Split by contract,** not by clause, so test contracts are never seen in training.

Report both micro- and macro-F1 for clause classification; macro-F1 over 100 labels is much harder to push above 0.88, so state which one the BO-2 figure uses. CUAD and LEDGAR are US contracts: they teach what clauses are, while Pakistani enforceability comes from the Phase 2 contract\_analysis pairs and RAG.

## Phase 2 data mix

Final mix, decided on 22 November 2026: **every English Q&A pair except laws\_applied, 13,841 pairs**, plus 690 abstention examples. The training files are already built by `scripts/09_build_finetune_data.py`.

| Type | Pairs used | Train | Validation | Test | Agent it trains |
| --- | --- | --- | --- | --- | --- |
| law\_lookup | 5,572 (all) | 4,422 | 567 | 583 | All agents (citation accuracy) |
| citizen\_advice | 2,307 | 1,884 | 199 | 224 | Citizen advisory |
| judicial\_reasoning | 2,288 | 1,821 | 234 | 233 | Judge simulation (Module 2) |
| statute\_explain | 1,422 | 1,134 | 129 | 159 | Advisory, Module 6 |
| legal\_issue | 1,298 (all) | 1,068 | 103 | 127 | Judge simulation |
| contract\_analysis | 954 | 755 | 87 | 112 | Contract intelligence (Module 1) |
| abstention (added) | 690 | 554 | 65 | 71 | All agents (say when sources do not cover it) |
| **Total** | **14,531** | **11,638** | **1,384** | **1,509** |  |

**Left out: laws\_applied (1,500) and Roman Urdu (1,230).** laws\_applied as "case name → list of citations" would teach the model to invent citations (BR-5); it stays in the dataset as a test set for citation extraction and retrieval, and as knowledge-graph data. Roman Urdu is left out to match LI-2 (English only in the first release).

**law\_lookup is kept in full (5,572 pairs, 38% of the training examples).** It covers 4,037 different sections and Articles from 376 Acts and no source appears more than 6 times, so there is no repetition. Watch in evaluation whether answers become too short; if they do, rebuild with fewer lookups.

**Every example carries its source text,** including law\_lookup and legal\_issue, so the model learns to read a section or judgment and cite it, never to recall citations from memory.

**legal\_issue (all 1,298 kept)** answers are stitched from quotations ("The court framed the issue as follows: … Its reasoning began: …"). If the model starts copying that phrasing, rebuild keeping only judge-score-5 pairs (1,125).

## Training example format

Each example is one chat in the same shape the LangGraph agents will send at run time: an agent-specific system prompt, then the retrieved sources and the user's question, then the answer. Training only on the answer tokens (not the prompt) keeps the model from learning to echo sources.

```json
{"messages": [
  {"role": "system", "content": "You are LegalMind's citizen legal assistant for Pakistan. Answer only from the SOURCES. Cite the section or Article you rely on. Use plain language. If the sources do not answer the question, say so."},
  {"role": "user", "content": "SOURCES:\n[1] Section 20, Payment of Wages Act 1936: (1) Whoever being responsible for the payment of wages ... shall be punishable with fine which may extend to five hundred rupees ...\n[2] Section 5, Payment of Wages Act 1936: ...\n\nQUESTION: My employer has not paid my salary for three months. Can he be punished?"},
  {"role": "assistant", "content": "Under Section 20 of the Payment of Wages Act 1936 [1], an employer who breaks the wage-payment rules can be fined up to 500 rupees ... For your specific case, consult a lawyer."}
]}
```

| Agent | System prompt says | Output shape |
| --- | --- | --- |
| Citizen advisory | plain language, cite the section, admit when sources do not cover it | short answer + citation |
| Contract intelligence | judge the clause against the sources only | Verdict (Enforceable / Not enforceable / Partly enforceable), reasons, safer wording |
| Judge simulation | reason from the facts and the given judgment text only | decision and reasons; optionally the five-part ruling of FR2 |
| General / Module 6 | answer the legal question from the sources | answer + citation |

**Add distractors.** Real retrieval returns five passages, not one. In about half the examples, add 1–3 extra passages that do not contain the answer (other sections of the same Act or legal area for statutes, a passage from another judgment of the same case type for judgments), and shuffle their order. The model then learns to find and cite the right passage among several.

**Add abstention examples.** For about 5% of examples, give only unrelated passages and train the answer "The provided sources do not cover this question, so I cannot answer it from them. Please consult a lawyer or provide the relevant law." This directly supports RAGAS faithfulness and BR-5.

The legal disclaimer (BR-4) is added by the app around every output, so it does not need to be trained into each answer.

## Preparing the data

`scripts/09_build_finetune_data.py` (written and run on 22 November 2026) turns `qa_pairs.jsonl` into the training files in `output/finetune/phase2/` in about a minute on the laptop. Its report is `output/logs/finetune_data_report.txt`.

1. **Select** the mix from the previous section (fixed `--seed 42` for the random samples; Roman Urdu and laws\_applied left out).
2. **Split by source, 80 / 10 / 10.** Group pairs by `source_ids`, then assign whole groups to train, validation or test. No statute section or judgment may appear in two splits, otherwise test scores measure memorisation instead of skill.
3. **Check the balance:** hashing by source gives every split each type in similar proportions; the report lists them.
4. **Build sources:** put each pair's `source_text` as one passage; add distractors (same Act or legal area for statutes, same case type for judgments, never a source from another split) and abstention cases (sections from unrelated Acts).
5. **Trim to length:** keep each example under 4,096 tokens; for long judgment excerpts cut from the middle and keep the start (facts) and end (decision), as the generation run did.
6. **Write** `train.jsonl`, `val.jsonl`, `test.jsonl` in the messages format, plus a report of counts per type, language and split.
7. **Add Phase 1 replay:** append ~10% CUAD/LEDGAR examples to `train.jsonl` only.
8. **Upload** the three files as a private Kaggle dataset (gzip if over the 10 MB browser upload limit; Kaggle unpacks it).

**Result (steps 1–6 done):** 11,638 training, 1,384 validation and 1,509 test examples; 6,958 of them carry 1–3 distractor passages; 0 sources shared between splits; about 970 tokens per example on average (maximum 4,058); about 11.3 million training tokens per epoch. Only 3 examples needed their source trimmed to fit, and 25 had stray U+FFFD characters removed. Each file has a `_meta.jsonl` twin (qa\_id, type, label, source ids) for evaluation. **Still to do:** step 7 (Phase 1 replay, after the Phase 1 files exist) and step 8 (upload; `train.jsonl` is 45 MB, so gzip it). Keep `test.jsonl` untouched until the final evaluation.

## Training setup

Use Unsloth (QLoRA with fast kernels) on a Kaggle T4, or plain PEFT + bitsandbytes + TRL `SFTTrainer` on Colab Pro. These are proven starting values for an 8B model with QLoRA; tune only the learning rate and epochs if validation loss misbehaves.

| Setting | Value | Why |
| --- | --- | --- |
| Quantisation | 4-bit NF4, double quantisation | Fits 8B in a 16 GB GPU (QLoRA) |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | Standard for instruction tuning at this data size |
| LoRA targets | q, k, v, o, gate, up, down projections | All linear layers adapt best |
| Learning rate | 2e-4 (Phase 1), 1e-4 (Phase 2), cosine, 3% warm-up | Lower Phase 2 rate protects Phase 1 skills |
| Epochs | 2 (Phase 2) | More starts to memorise answers |
| Batch | 2 per device × 8 gradient accumulation = 16 | Fits memory, stable updates |
| Max sequence length | 4,096 tokens | Judgment excerpts reach ~2,100 tokens |
| Precision | fp16 on T4 (no bf16 support); bf16 on A100 | Hardware limit |
| Loss on | Assistant tokens only | Model learns answers, not the sources |
| Checkpoints | Save and evaluate every 500 steps | Survives Kaggle's 12-hour session limit |

**Time (estimate).** Phase 2 is about 11.3 million training tokens per epoch, measured from the built files. On one T4 with Unsloth that is roughly 3 hours per epoch, so about 6 hours for two epochs; Phase 1 adds roughly 3–5 hours. An A100 is several times faster. Time the first 100 steps and recompute before committing a full run. Kaggle allows about 30 GPU hours a week, enough for both phases plus evaluation.

**Watch during training:** validation loss should fall and then flatten; if it rises after epoch 1, stop and keep the best checkpoint.

## Evaluation

Evaluate on `test.jsonl` and always compare against the **untuned LLaMA 3 8B Instruct with the same prompts and RAG**: the gap between the two is the evidence that fine-tuning helped.

| Metric | Target | Test data | How to measure |
| --- | --- | --- | --- |
| Citizen Q&A factual accuracy | > 85% (BO-2, QUA-2) | citizen\_advice + statute\_explain test pairs | A strong judge model scores each answer against the source; the team or a law student checks a random 100 by hand |
| Clause classification F1 | > 0.88 (BO-2, QUA-2) | CUAD / LEDGAR test splits | Macro-F1 over clause types |
| Citation accuracy | 100% (QUA-4) | all test pairs | Every Section, Article or case the answer names must appear in the given sources (reuse the checks in `scripts/08_validate_qa.py`) |
| RAGAS faithfulness / answer relevancy | > 0.85 / > 0.83 (BO-6, QUA-1) | 200–300 test questions run through the full RAG pipeline | RAGAS on question, retrieved contexts, answer |
| Retrieval hit rate@5 | report it | test questions with known `source_ids` | Share of questions whose source is in the top 5 retrieved |
| Contract verdict accuracy | report it | contract\_analysis test pairs | Predicted vs reference Enforceable / Not / Partly |
| Judicial decision accuracy | report it | judicial\_reasoning test pairs | Predicted decision vs reference `label` |
| Abstention | report it | test questions given unrelated sources | Share answered with "sources do not cover this" |

For the report, also record training time, GPU, final validation loss and the Roman Urdu decision. The scope's legal domain validator (a practising advocate or law faculty member) should review a sample of the final model's outputs during the Month 8 evaluation sprint.

## Using the model with RAG and deploying it

[Diagram: LegalMind answer flow at run time · SRS BR-4, BR-5 (see the online document)]

At run time the agents send the model exactly the format it was trained on: their system prompt, the five retrieved passages as `SOURCES`, and the question. A citation check then removes any Section, Article or case that was not retrieved and regenerates the passage (BR-5, QUA-4).

**Deploying.** Merge the LoRA adapter into the base weights and serve with vLLM behind FastAPI (SI-5); a 4-bit build fits a single 16 GB GPU. Keep the adapter and the merged model versioned on Hugging Face (private) with the training data hash, so results in the report can be reproduced. When the corpus is updated (LI-10), re-embed it in Pinecone; retrain only if new Q&A types are added.

**Provincial laws come later, through RAG, with no retraining.** The model is fine-tuned on federal law only. Fine-tuning teaches how to answer from given sources, so provincial Acts (Punjab first) can later be embedded in Pinecone and used straight away. To prepare: tag every embedded statute with `jurisdiction` (`Federal`, or `Islamabad` for ICT-only laws such as the Islamabad Rent Restriction Ordinance 2001), so the province selector (FR3.1) becomes a metadata filter; and tell the citizen agent, in its system prompt, to flag tenancy, consumer and labour questions from outside Islamabad as possibly governed by provincial law.

## Mistakes to avoid

Tick these before starting a training run.

- [ ] Every Phase 2 example has its sources in the prompt; none is "question → answer" alone.
- [ ] No laws\_applied or law\_lookup pair asks for citations from a case or Act name without the text.
- [ ] Train, validation and test share no `source_ids`.
- [ ] law\_lookup kept in full (decided); after evaluation, check that answers are not too short.
- [ ] About 10% Phase 1 (CUAD/LEDGAR) replay examples are in the Phase 2 training set.
- [ ] Loss is computed on assistant tokens only.
- [ ] The prompt format used in training matches what the LangGraph agents send at run time (same system prompts, same `SOURCES:` layout).
- [ ] Roman Urdu and laws\_applied left out of training (decided 22 November 2026).
- [ ] The untuned base model is evaluated with the same prompts, for comparison.
- [ ] The PakLex corpus itself is never added as plain text to fine-tuning; law reaches the model through RAG.
- [ ] Gated-model licence accepted and `HF_TOKEN` stored as a Kaggle secret, not in the notebook.
