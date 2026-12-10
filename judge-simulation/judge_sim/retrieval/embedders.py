"""Dense embedders. `SBertEmbedder` is the production choice (FE-2: Sentence-BERT).
`TfidfLsaEmbedder` is a dependency-light fallback for offline dev and unit tests."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class Embedder(ABC):
    name: str = "base"
    dim: int = 0

    def fit(self, texts: list[str]) -> "Embedder":  # only needed by corpus-fitted embedders
        return self

    @abstractmethod
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Return L2-normalised float32 vectors, shape (n, dim)."""

    def save(self, path: Path) -> None:
        pass

    @classmethod
    def load(cls, path: Path, **kw) -> "Embedder":
        return cls(**kw)


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


BUNDLED_MODEL_DIR = "sbert_model"


class SBertEmbedder(Embedder):
    name = "sbert"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 1000
        )
        return np.asarray(vecs, dtype=np.float32)

    def save(self, path: Path) -> None:
        # Bundle the model with the index so serving never needs Hugging Face access.
        self.model.save(str(path / BUNDLED_MODEL_DIR))
        (path / "embedder.txt").write_text(f"sbert\n{self.model_name}\n")

    @classmethod
    def load(cls, path: Path, **kw) -> "SBertEmbedder":
        lines = (path / "embedder.txt").read_text().splitlines()
        name = lines[1] if len(lines) > 1 else kw.get("model_name")
        bundled = path / BUNDLED_MODEL_DIR
        if bundled.is_dir():
            obj = cls(model_name=str(bundled), device=kw.get("device"))
            obj.model_name = name or obj.model_name
            return obj
        return cls(model_name=name, device=kw.get("device"))


class TfidfLsaEmbedder(Embedder):
    """TF-IDF + truncated SVD (latent semantic analysis). Fitted on the corpus."""

    name = "tfidf"

    def __init__(self, dim: int = 256):
        self.target_dim = dim
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: list[str]) -> "TfidfLsaEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, max_features=200_000,
                                          stop_words="english")
        X = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.target_dim, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        self.dim = k
        return self

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("TfidfLsaEmbedder must be fitted or loaded before encode()")
        terms = self.vectorizer.transform(texts)
        if terms.shape[0] == 1:
            # Query projection only needs SVD columns for terms present in the query.
            projected = self.svd.components_[:, terms.indices] @ terms.data
            return _normalise(projected.reshape(1, -1))
        return _normalise(self.svd.transform(terms))

    def save(self, path: Path) -> None:
        import joblib

        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd, "dim": self.dim}, path / "embedder.joblib")
        (path / "embedder.txt").write_text("tfidf\n")

    @classmethod
    def load(cls, path: Path, **kw) -> "TfidfLsaEmbedder":
        import joblib

        obj = cls()
        d = joblib.load(path / "embedder.joblib")
        obj.vectorizer, obj.svd, obj.dim = d["vectorizer"], d["svd"], d["dim"]
        return obj


def make_embedder(kind: str, sbert_model: str = "") -> Embedder:
    if kind == "sbert":
        return SBertEmbedder(sbert_model) if sbert_model else SBertEmbedder()
    if kind == "tfidf":
        return TfidfLsaEmbedder()
    raise ValueError(f"unknown embedder {kind!r}")


def load_embedder(path: Path) -> Embedder:
    kind = (path / "embedder.txt").read_text().splitlines()[0].strip()
    return {"sbert": SBertEmbedder, "tfidf": TfidfLsaEmbedder}[kind].load(path)
