# Sentence-BERT index: build results (6 Dec 2026)

Built on Kaggle (GPU T4) with `scripts/kaggle_build_sbert_index.ipynb`, version 2 of
https://www.kaggle.com/code/saadjamil786/notebook07f73a8e2a (Output tab: `sbert_index.zip`, 489 MB).

* Corpus: 8,563 judgments → 155,220 chunks, plus 26,114 statute sections (downloaded from the LegalMind_AI GitHub repo).
* Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim), bundled in `index/sbert_model/`.
* Embedding time: 9 minutes on GPU.

| | TF-IDF/LSA (old) | Sentence-BERT (new) |
| --- | --- | --- |
| Self-retrieval hit@5 (n=200) | 0.995 | 0.995 |
| Search latency p50 / p95 | 186 / 215 ms (4-core CPU) | 26 / 47 ms (Kaggle GPU; expect more on CPU) |

## Topic check (scripts/check_topics.py)

**Contract, unpaid construction materials**

| # | TF-IDF | Sentence-BERT |
| --- | --- | --- |
| 1 | SAASA Corporation v Sefam (LHC 2024) | Rana Masood Iqbal v Muhammad Ayub Iqbal Rana (IHC 2022, unpaid sums under a business agreement) |
| 2 | Ijaz Ali v Muhammad Shafi Khan (IHC 2025) | Ijaz Ahmad Khan v Eden Developers (LHC 2020, payment instalments under an agreement) |
| 3 | Syed Asad Ali v Sheikh Amin Jan (IHC 2025) | Mian Abdul Waheed v Muhammad Saleem (LHC 2015, breach of agreement) |
| 4 | National Bank v Kohinoor Spinning Mills (LHC 2021) | Authorized officer v Sui Northern Gas (SCP, compensation under s.74 Contract Act) |
| 5 | OGDCL v Muhammad Ilyas Mian (IHC 2017, jurisdictional error in an interim order) | Ijaz Ali v Muhammad Shafi Khan (IHC 2025, non-performance of agreement, money paid) |

**Employment, dismissal without show cause**

| # | TF-IDF | Sentence-BERT |
| --- | --- | --- |
| 1 | Saima Tasneem v PPRA (IHC 2020) | Trading Corporation of Pakistan v Sacked Employees Review Board (IHC 2017) |
| 2 | Govt of KPK v Noor-ul-Amin (SCP 2021) | Civil Appeal 491/2012 (SCP 2019, reinstatement with back pay) |
| 3 | Muzammil Iqbal v Punjab Emergency Service (LHC 2021) | PARC v Khurram Bashir (IHC 2023, reinstatement of sacked employee) |
| 4 | Dr. Fayyas Ahmad Cheema v PESSI (LHC 2016) | Baber Maseeh v Cantonment Executive Officer (LHC 2026, service benefits after reinstatement) |
| 5 | Muhammad Jehangir Awan v IHC (IHC 2023) | Muhammad Jehangir Awan v IHC (IHC 2023, full back benefits on reinstatement) |

Reading the excerpts: for the contract case Sentence-BERT drops the two clearly off-topic hits
(the OGDCL interim-order case and an unrelated appeal) and returns five agreement/payment cases.
For the employment case both are on topic; Sentence-BERT leans toward reinstatement and back
benefits, TF-IDF keeps the one case that turns on the missing show-cause notice (Saima Tasneem).
The `on-topic` tag in check_topics.py is only a keyword check, so read the excerpts as well.
