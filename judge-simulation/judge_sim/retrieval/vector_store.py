"""Vector stores: in-memory numpy (dev, tests, single-node demo) and Pinecone (production)."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, ids: list[str], vectors: np.ndarray, metadata: list[dict] | None = None) -> None: ...

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity)] best first."""

    def save(self, path: Path) -> None:
        pass


class InMemoryVectorStore(VectorStore):
    def __init__(self):
        self.ids: list[str] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def upsert(self, ids, vectors, metadata=None):
        vectors = np.asarray(vectors, dtype=np.float32)
        self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])
        self.ids.extend(ids)

    def query(self, vector, top_k):
        if not self.ids:
            return []
        sims = self.matrix @ np.asarray(vector, dtype=np.float32).ravel()
        k = min(top_k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self.ids[i], float(sims[i])) for i in idx]

    def save(self, path: Path) -> None:
        np.save(path / "vectors.npy", self.matrix)
        (path / "vector_ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, path: Path) -> "InMemoryVectorStore":
        s = cls()
        s.matrix = np.load(path / "vectors.npy")
        s.ids = json.loads((path / "vector_ids.json").read_text())
        return s


class PineconeVectorStore(VectorStore):
    """Requires `pip install pinecone` and PINECONE_API_KEY in the environment.
    The index must exist with dimension == embedder.dim and metric 'cosine'."""

    def __init__(self, index_name: str, namespace: str = "judgments", api_key: str | None = None):
        import os

        from pinecone import Pinecone

        self.pc = Pinecone(api_key=api_key or os.environ["PINECONE_API_KEY"])
        self.index = self.pc.Index(index_name)
        self.namespace = namespace

    def upsert(self, ids, vectors, metadata=None, batch: int = 200):
        metadata = metadata or [{} for _ in ids]
        for i in range(0, len(ids), batch):
            self.index.upsert(
                vectors=[
                    {"id": cid, "values": vec.tolist(), "metadata": meta}
                    for cid, vec, meta in zip(ids[i:i + batch], vectors[i:i + batch], metadata[i:i + batch])
                ],
                namespace=self.namespace,
            )

    def query(self, vector, top_k):
        res = self.index.query(vector=np.asarray(vector).ravel().tolist(), top_k=top_k,
                               namespace=self.namespace, include_metadata=False)
        return [(m["id"], float(m["score"])) for m in res["matches"]]
