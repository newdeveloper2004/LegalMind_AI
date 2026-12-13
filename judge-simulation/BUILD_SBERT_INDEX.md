# Build the Sentence-BERT index (Kaggle or laptop)

The current index uses the TF-IDF stand-in, so some precedents are off-topic. Pick **one** option
below. Both produce the same `artifacts/index/` folder. It now includes its own copy of the
Sentence-BERT model (`artifacts/index/sbert_model/`), so the server that uses it never needs
Hugging Face access.

You need three files:
* `judge-simulation.zip` (from the project folder, already updated)
* `output/court_judgments/cleaned_judgments.jsonl.gz`
* `output/statutes/all_statutes.csv`

## Option A: Kaggle (free GPU, about 15 minutes)

1. kaggle.com → **Datasets → New Dataset**. Upload the three files above, set it **Private**, name it e.g. `legalmind-data`, click **Create**.
2. kaggle.com → **Code → New Notebook → File → Import Notebook**, and upload
   `judge-simulation/scripts/kaggle_build_sbert_index.ipynb` (unzip `judge-simulation.zip` first to get it).
3. Right-hand panel:
   * **Input → Add Input** → your `legalmind-data` dataset.
   * **Session options → Accelerator → GPU T4 x2**.
   * **Session options → Internet → On** (Kaggle asks you to verify a phone number once).
4. **Run all**. Check the last three cells:
   * `eval-retrieval` prints `self_hit_at_5` (TF-IDF scored 0.995; Sentence-BERT should be similar or better).
   * `check_topics.py` prints the top 5 precedents for the contract and employment sample cases. Each line is
     tagged `on-topic` or `CHECK`. Most should be `on-topic`.
5. **Output** panel (`/kaggle/working`) → download **`sbert_index.zip`** (several hundred MB).

## Option B: laptop (CPU about 1 hour, NVIDIA GPU about 10 minutes)

From the folder that contains both `judge-simulation/` and `output/`:

```bash
cd judge-simulation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=$PWD                                  # Windows PowerShell: $env:PYTHONPATH = $PWD

python -m judge_sim build-index --embedder sbert \
  --judgments ../output/court_judgments/cleaned_judgments.jsonl.gz \
  --statutes  ../output/statutes/all_statutes.csv

python -m judge_sim eval-retrieval --n 200
python scripts/check_topics.py
```

If the model download fails on your network, set a mirror first: `export HF_ENDPOINT=https://hf-mirror.com`.

## Bringing the index back

Back up the old TF-IDF index, then replace it:

```bash
cd judge-simulation
mv artifacts/index artifacts/index_tfidf
unzip ~/Downloads/sbert_index.zip -d artifacts/      # creates artifacts/index/
cat artifacts/index/index_meta.json                  # "embedder": "sbert", n_chunks ≈ 155220
python scripts/check_topics.py                       # same top 5 as on Kaggle
```

Restart the API (`python -m judge_sim serve`, or rebuild/remount the Docker image's `/app/artifacts`).
No other settings change: the server reads `embedder.txt` in the index to pick Sentence-BERT.

The index is too big for the project folder's chat upload, so keep it on your laptop or server.
If you want me to review the result, upload `artifacts/index/topic_check_sbert.json` and
`artifacts/index/eval_sbert.json` (both small) to the project.
