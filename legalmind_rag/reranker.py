"""Cross-encoder reranker: BAAI bge-reranker-v2-m3 (ONNX int8, onnx-community export) on CPU via onnxruntime.

Reads (query, passage) pairs together, so it judges relevance far better than the first-stage search; used on
the top ~15-20 hybrid candidates. score = sigmoid(logit) in [0, 1].
"""

import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "bge-reranker-v2-m3")


class Reranker:
    # relevance gates (tuned in scripts/18_eval_rag.py; see output/logs/rag_eval_report.txt)
    answer_min = 0.03      # citizen Q&A: below this best score -> no answer from the model (off-topic tests scored
                           # 0.001-0.012, casual legal questions ~0.05+); to be tuned in scripts/18_eval_rag.py
    law_min = 0.05         # judge mode: drop law hits below this

    def __init__(self, model_dir=MODEL_DIR, max_len=512, threads=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_len, strategy="only_second")
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        path = os.path.join(model_dir, "onnx", "model_int8.onnx")
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def scores(self, query, passages, batch=8):
        out = []
        for i in range(0, len(passages), batch):
            enc = self.tok.encode_batch([(query, p) for p in passages[i:i + batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            logits = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0].reshape(-1)
            out.extend((1 / (1 + np.exp(-logits))).tolist())
        return out

    def rerank(self, query, hits):
        """hits from Retriever.search -> same dicts with 'rerank' score, best first."""
        if not hits:
            return []
        t0 = time.time()
        s = self.scores(query, [f"{h['header']}\n{h['text']}" for h in hits])
        for h, x in zip(hits, s):
            h["rerank"] = round(float(x), 4)
        self.last_seconds = time.time() - t0
        return sorted(hits, key=lambda h: -h["rerank"])


class AutoReranker:
    """Uses the reranker on the Kaggle model server's second GPU (POST <server>/rerank, ~0.5 s for 20 passages);
    falls back to the local CPU reranker on fewer, shorter passages (~7 s for 8) when the server is not reachable.
    Same scores either way (same bge-reranker-v2-m3 model)."""
    answer_min = Reranker.answer_min
    law_min = Reranker.law_min

    def __init__(self, llm=None, local_candidates=8, local_max_len=256):
        self.llm = llm
        self._local = None
        self.local_candidates, self.local_max_len = local_candidates, local_max_len
        self.last_where = None

    def set_llm(self, llm):
        self.llm = llm

    @property
    def remote_url(self):
        base = getattr(self.llm, "base_url", None)
        return base[:-3] + "/rerank" if base and base.endswith("/v1") else None

    @property
    def max_candidates(self):
        return 20 if self.remote_url else self.local_candidates

    def local(self):
        if self._local is None:
            self._local = Reranker(max_len=self.local_max_len)
        return self._local

    def rerank(self, query, hits):
        if not hits:
            return []
        t0 = time.time()
        url = self.remote_url
        if url:
            import requests
            try:
                r = requests.post(url, timeout=60, headers={"Authorization": f"Bearer {self.llm.key}"},
                                  json={"query": query, "passages": [f"{h['header']}\n{h['text']}" for h in hits]})
                r.raise_for_status()
                for h, x in zip(hits, r.json()["scores"]):
                    h["rerank"] = round(float(x), 4)
                self.last_where, self.last_seconds = "gpu", time.time() - t0
                return sorted(hits, key=lambda h: -h["rerank"])
            except Exception:  # noqa: BLE001  server down -> CPU
                pass
        out = self.local().rerank(query, hits[:self.local_candidates]) + \
            [dict(h, rerank=0.0) for h in hits[self.local_candidates:]]
        self.last_where, self.last_seconds = "cpu", time.time() - t0
        return out
