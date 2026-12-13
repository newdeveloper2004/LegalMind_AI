"""Split judgments into overlapping word windows for embedding and BM25."""
from __future__ import annotations

import re

from ..schemas import Chunk, Judgment


def chunk_judgment(j: Judgment, words: int = 220, overlap: int = 40) -> list[Chunk]:
    toks = re.sub(r"\s+", " ", j.text).strip().split(" ")
    if not toks:
        return []
    step = max(1, words - overlap)
    chunks: list[Chunk] = []
    for n, start in enumerate(range(0, len(toks), step)):
        piece = " ".join(toks[start:start + words])
        if len(piece) < 40 and chunks:
            break
        chunks.append(Chunk(chunk_id=f"{j.doc_id}::{n}", doc_id=j.doc_id, ordinal=n, text=piece))
        if start + words >= len(toks):
            break
    return chunks
