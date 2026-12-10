"""One-time setup for the LegalMind app: downloads what is too big for the GitHub repository.

    python application/setup_app.py      (from the repository folder; or `python setup_app.py` inside application/)

Everything is put inside application/:
1. Search indexes (application/output/rag/, ~860 MB unpacked): chunk texts (SQLite), bge-m3 embeddings, BM25 index and
   precedent cards. Downloaded from this repository's GitHub Release.
2. Query encoder: BAAI/bge-m3 (official ONNX export) -> models/bge-m3/onnx/ (~2.2 GB), from Hugging Face.
3. Reranker: onnx-community/bge-reranker-v2-m3-ONNX (int8) -> models/bge-reranker-v2-m3/ (~560 MB), from Hugging Face.

Steps that are already done are skipped, so it is safe to run again after an interrupted download.
"""
import hashlib
import os
import sys
import zipfile

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))          # the application/ folder
RELEASE = "https://github.com/newdeveloper2004/LegalMind_AI/releases/download/app-v1/legalmind_rag_index.zip"
INDEX_SHA256 = "57dfb21aef4436ede68604929a422320a22a12818e3847c4388f6e27f5ae18e5"
RAG = os.path.join(ROOT, "output", "rag")
NEEDED = ["chunks.sqlite", "embeddings.npy", "chunk_ids.json", "precedent_cards.json",
          os.path.join("bm25", "params.index.json")]


def download(url, dest):
    tmp = dest + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done = int(r.headers.get("content-length", 0)), 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def indexes():
    if all(os.path.exists(os.path.join(RAG, n)) for n in NEEDED):
        print("[1/3] search indexes: already present")
        return
    os.makedirs(RAG, exist_ok=True)
    zpath = os.path.join(ROOT, "legalmind_rag_index.zip")
    if os.path.exists(zpath):
        print("[1/3] search indexes: using legalmind_rag_index.zip in the application folder")
    else:
        print("[1/3] search indexes: downloading from the GitHub Release (~440 MB)")
        try:
            download(RELEASE, zpath)
        except requests.HTTPError:
            # the repository is private: release files need a signed-in browser
            sys.exit("  could not download it (the repository is private).\n"
                     "  Open https://github.com/newdeveloper2004/LegalMind_AI/releases/tag/app-v1 while signed in to\n"
                     "  GitHub, download legalmind_rag_index.zip, put it in the application folder and run this script again.")
    if sha256(zpath) != INDEX_SHA256:
        os.remove(zpath)
        sys.exit("  checksum mismatch: the download was damaged, run the script again")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(ROOT)               # the zip holds output/rag/...
    os.remove(zpath)
    print("  done")


def models():
    from huggingface_hub import snapshot_download
    enc = os.path.join(ROOT, "models", "bge-m3")
    if os.path.exists(os.path.join(enc, "onnx", "model.onnx_data")):
        print("[2/3] bge-m3 query encoder: already present")
    else:
        print("[2/3] bge-m3 query encoder: downloading from Hugging Face (~2.2 GB)")
        snapshot_download("BAAI/bge-m3", allow_patterns=["onnx/*"], local_dir=enc)
    rr = os.path.join(ROOT, "models", "bge-reranker-v2-m3")
    if os.path.exists(os.path.join(rr, "onnx", "model_int8.onnx")):
        print("[3/3] bge-reranker-v2-m3: already present")
    else:
        print("[3/3] bge-reranker-v2-m3: downloading from Hugging Face (~560 MB)")
        snapshot_download("onnx-community/bge-reranker-v2-m3-ONNX", local_dir=rr,
                          allow_patterns=["config.json", "special_tokens_map.json", "tokenizer.json",
                                          "tokenizer_config.json", "onnx/model_int8.onnx"])


if __name__ == "__main__":
    indexes()
    models()
    print("\nSetup complete. Start the app with:  .\\application\\start_app.ps1   (Windows)   then open http://localhost:8000")
