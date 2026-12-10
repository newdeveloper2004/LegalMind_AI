"""Sparse BM25 (Okapi) over chunks, vectorised with scipy so 150k+ chunks score in milliseconds."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import sparse

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
# Generic English stopwords plus boilerplate that appears in nearly every judgment.
STOPWORDS = frozenset(
    """a an the and or of to in on for by with as at from is are was were be been being this that these those it its
    which who whom whose there their them they he she his her him has have had not no but if then than so such into
    upon under over also any all may shall will would should could can said learned counsel court honourable hon ble
    mr ms dr sahib petitioner respondent appellant judgment order dated present""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.ids: list[str] = []
        self.weights: sparse.csc_matrix | None = None  # (n_docs, vocab) precomputed BM25 term weights

    def fit(self, ids: list[str], texts: list[str]) -> "BM25Index":
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        for r, t in enumerate(texts):
            toks = tokenize(t)
            lengths[r] = len(toks)
            counts: dict[int, int] = {}
            for tok in toks:
                c = self.vocab.setdefault(tok, len(self.vocab))
                counts[c] = counts.get(c, 0) + 1
            rows.extend([r] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        n = len(texts)
        tf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n, len(self.vocab)))
        df = np.bincount(tf.indices, minlength=len(self.vocab)).astype(np.float32)
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = float(lengths.mean()) if n else 1.0
        denom_doc = self.k1 * (1 - self.b + self.b * lengths / max(avgdl, 1e-6))
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + denom_doc[tf.row]) * idf[tf.col]
        self.weights = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.ids = list(ids)
        return self

    def query(self, text: str, top_k: int) -> list[tuple[str, float]]:
        cols = sorted({self.vocab[t] for t in tokenize(text) if t in self.vocab})
        if not cols or self.weights is None:
            return []
        scores = np.asarray(self.weights[:, cols].sum(axis=1)).ravel()
        k = min(top_k, int((scores > 0).sum()))
        if k == 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.ids[i], float(scores[i])) for i in idx]

    def save(self, path: Path) -> None:
        sparse.save_npz(path / "bm25_weights.npz", self.weights.tocsr())
        (path / "bm25_meta.json").write_text(json.dumps({"vocab": self.vocab, "ids": self.ids, "k1": self.k1, "b": self.b}))

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        meta = json.loads((path / "bm25_meta.json").read_text())
        obj = cls(meta["k1"], meta["b"])
        obj.vocab, obj.ids = meta["vocab"], meta["ids"]
        obj.weights = sparse.load_npz(path / "bm25_weights.npz").tocsc()
        return obj
