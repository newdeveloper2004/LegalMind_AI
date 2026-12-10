"""LegalMind hybrid retriever: bge-m3 dense search (FAISS) + BM25 keyword search, fused with Reciprocal Rank Fusion.

Runs on CPU without PyTorch (the bge-m3 query encoder is the official ONNX export, run with onnxruntime).

    from legalmind_rag.retriever import Retriever
    r = Retriever()
    hits = r.search("punishment for qatl-i-amd", k=5)
    prompt_sources = r.render(hits)          # "SOURCES:\n[1] Section 302, Pakistan Penal Code 1860:\n..."
"""

import json
import os
import sqlite3
import time

import bm25s
import faiss
import numpy as np

from .text import bm25_tokens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG = os.path.join(ROOT, "output", "rag")
MODEL_DIR = os.path.join(ROOT, "models", "bge-m3", "onnx")
TOK_PER_WORD = 1.45   # same estimate as the fine-tuning data scripts


class QueryEncoder:
    """bge-m3 dense query vectors via onnxruntime (CLS pooling + L2 norm, as sentence-transformers does)."""

    def __init__(self, model_dir=MODEL_DIR, max_len=512):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def encode(self, texts):
        enc = self.tok.encode_batch(list(texts))
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        feed = {k: v for k, v in feed.items() if k in self.inputs}
        outs = dict(zip(self.outputs, self.sess.run(None, feed)))
        if "dense_vecs" in outs:                       # BAAI export: pooled + normalised already
            v = outs["dense_vecs"]
        else:                                          # plain encoder export: CLS token of the last layer
            v = outs[self.outputs[0]][:, 0, :]
        v = v.astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Retriever:
    def __init__(self, rag_dir=RAG, encoder=None, verbose=True):
        t0 = time.time()
        self.ids = json.load(open(os.path.join(rag_dir, "chunk_ids.json"), encoding="utf-8"))
        emb = np.load(os.path.join(rag_dir, "embeddings.npy")).astype(np.float32)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        del emb
        self.bm25 = bm25s.BM25.load(os.path.join(rag_dir, "bm25"))
        self.db = sqlite3.connect(os.path.join(rag_dir, "chunks.sqlite"), check_same_thread=False)
        types = [t for (t,) in self.db.execute("SELECT doc_type FROM chunks ORDER BY row")]
        self.type_rows = {t: np.array([i for i, x in enumerate(types) if x == t], dtype=np.int64)
                          for t in set(types)}
        self.encoder = encoder or QueryEncoder()
        if verbose:
            print(f"Retriever ready: {self.index.ntotal} chunks in {time.time() - t0:.1f} s")

    # ---------------------------------------------------------------- search
    def _allowed(self, doc_types):
        return np.sort(np.concatenate([self.type_rows.get(t, np.array([], np.int64)) for t in doc_types]))

    def dense(self, query, n=50, doc_types=None):
        q = self.encoder.encode([query])
        if doc_types:                                   # search only inside the chosen source types
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(self._allowed(doc_types)))
            scores, rows = self.index.search(q, n, params=params)
        else:
            scores, rows = self.index.search(q, n)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]

    def keyword(self, query, n=50, doc_types=None):
        toks = bm25_tokens(query)
        if not toks:
            return []
        kw = {}
        if doc_types:
            mask = np.zeros(len(self.ids), dtype=np.float32)
            mask[self._allowed(doc_types)] = 1.0
            kw["weight_mask"] = mask
        rows, scores = self.bm25.retrieve([toks], k=n, show_progress=False, **kw)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0]) if s > 0]

    def search(self, query, k=5, doc_types=None, n_candidates=50, rrf_k=60, per_doc=2):
        """Hybrid search. doc_types: e.g. {"statute", "constitution"} to restrict the source kind.
        per_doc: at most this many chunks from one judgment/section, so results are not all one document."""
        fused = {}
        for ranked in (self.dense(query, n_candidates, doc_types), self.keyword(query, n_candidates, doc_types)):
            for rank, (row, _) in enumerate(ranked):
                fused[row] = fused.get(row, 0.0) + 1.0 / (rrf_k + rank + 1)
        out, per = [], {}
        for row, score in sorted(fused.items(), key=lambda x: -x[1]):
            c = self.chunk(row)
            if doc_types and c["doc_type"] not in doc_types:
                continue
            if per.get(c["doc_id"], 0) >= per_doc:
                continue
            per[c["doc_id"]] = per.get(c["doc_id"], 0) + 1
            c["score"] = round(score, 5)
            out.append(c)
            if len(out) == k:
                break
        return out

    def first_chunk(self, doc_id):
        r = self.db.execute("SELECT row FROM chunks WHERE doc_id=? ORDER BY row LIMIT 1", (doc_id,)).fetchone()
        return self.chunk(r[0]) if r else None

    def chunk(self, row):
        r = self.db.execute("SELECT chunk_id, doc_id, doc_type, header, title, text, meta FROM chunks WHERE row=?",
                            (row,)).fetchone()
        return {"row": row, "chunk_id": r[0], "doc_id": r[1], "doc_type": r[2], "header": r[3], "title": r[4],
                "text": r[5], **json.loads(r[6])}

    # ---------------------------------------------------------------- prompt
    @staticmethod
    def render(hits, question=None, max_tokens=2600):
        """Format hits exactly like the fine-tuning prompts: 'SOURCES:\\n[1] {header}:\\n{text}' (+ QUESTION)."""
        parts, used = [], 0
        for h in hits:
            cost = int((len(h["header"].split()) + len(h["text"].split())) * TOK_PER_WORD) + 8
            if parts and used + cost > max_tokens:
                break
            parts.append(f"[{len(parts) + 1}] {h['header']}:\n{h['text']}")
            used += cost
        body = "SOURCES:\n" + "\n\n".join(parts)
        return f"{body}\n\nQUESTION: {question}" if question else body
