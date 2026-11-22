# External datasets used for Phase 1 fine-tuning

These two public datasets are used for Phase 1 (clause understanding) of the LegalMind QLoRA fine-tuning.
They are **not** part of PakLex and are included here unchanged, under their own licences.

| Folder | Dataset | Source | Licence | Contents |
| --- | --- | --- | --- | --- |
| `cuad/` | CUAD v1 (Contract Understanding Atticus Dataset) | Hugging Face `theatticusproject/cuad` (files `CUAD_v1/CUAD_v1.json`, `CUAD_v1/master_clauses.csv`) | CC BY 4.0 | 510 commercial contracts annotated by lawyers for 41 clause categories (20,910 questions, 6,702 with a marked clause) |
| `ledgar/` | LEDGAR, LexGLUE version | Hugging Face `coastalcph/lex_glue`, config `ledgar` | CC BY 4.0 | 60,000 / 10,000 / 10,000 contract provisions (train / validation / test), 100 provision types |

Downloaded on 22 November 2026.

## Credit (required by CC BY 4.0)

- D. Hendrycks, C. Burns, A. Chen and S. Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review,"
  NeurIPS Datasets and Benchmarks, 2021. The Atticus Project.
- D. Tuggener, P. von Däniken, T. Peetz and M. Cieliebak, "LEDGAR: A Large-Scale Multi-label Corpus for Text
  Classification of Legal Provisions in Contracts," in Proc. LREC, 2020.
- I. Chalkidis et al., "LexGLUE: A Benchmark Dataset for Legal Language Understanding in English," in Proc. ACL, 2022.

Both datasets are drawn from US contracts. They teach what contract clauses are; Pakistani enforceability comes from
PakLex (Phase 2) and RAG. See `dataset and finetuning guide/` for how they are used.
