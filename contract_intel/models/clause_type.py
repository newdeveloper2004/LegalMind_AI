"""Clause-type hint from the LegalBERT classifier, with a heading-keyword fallback. Not a source of truth: used as a hint only."""
import os, json, re

HEAD_MAP = [("indemn", "Indemnification"), ("non-compet|non compet|restraint", "Non-Compete"), ("exclusiv", "Exclusivity"),
 ("limitation of liab|liability", "Cap On Liability"), ("liquidated|penalt", "Liquidated Damages"), ("terminat", "Terminations"),
 ("renew", "Renewal Term"), ("governing law|governed", "Governing Law"), ("jurisdiction|venue", "Jurisdictions"),
 ("arbitrat|dispute", "Arbitration"), ("confiden", "Confidentiality"), ("intellectual|inventions|copyright", "Intellectual Property"),
 ("assign", "Assignments"), ("insurance", "Insurance"), ("payment|price|fees|remuneration|salary", "Payments"),
 ("notice", "Notices"), ("entire agreement|integration", "Entire Agreement"), ("severab", "Severability"),
 ("amend|modif|variation", "Modifications"), ("waiver", "Waivers"), ("warrant", "Warranties"), ("force majeure", "Force Majeure"),
 ("deposit|rent", "Payments"), ("utilit", "Payments"), ("repair", "Costs")]

def heading_type(heading):
    h = (heading or "").lower()
    for pat, label in HEAD_MAP:
        if re.search(pat, h):
            return label
    return None

class ClauseTyper:
    def __init__(self, model_dir=None, threshold=0.5):
        self.threshold, self.model = threshold, None
        if model_dir and os.path.exists(os.path.join(model_dir, "config.json")):
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
            self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
            print(f"[clause_type] loaded {model_dir}")
        else:
            print("[clause_type] model folder not found -> heading keywords only")

    def predict(self, clauses, batch=16):
        """clauses: [{'text','heading'}] -> [{'type','confidence','source'}]"""
        out = [None] * len(clauses)
        if self.model:
            for i in range(0, len(clauses), batch):
                texts = [c["text"] for c in clauses[i:i + batch]]
                enc = self.tok(texts, truncation=True, max_length=256, padding=True, return_tensors="pt")
                with self.torch.inference_mode():
                    p = self.torch.softmax(self.model(**enc).logits, -1)
                conf, idx = p.max(-1)
                for j, (cf, ix) in enumerate(zip(conf.tolist(), idx.tolist())):
                    out[i + j] = {"type": self.id2label[ix], "confidence": round(cf, 3), "source": "classifier"}
        for k, c in enumerate(clauses):
            cur = out[k]
            if cur is None or cur["confidence"] < self.threshold:
                ht = heading_type(c.get("heading"))
                if ht:
                    out[k] = {"type": ht, "confidence": cur["confidence"] if cur else 0.0, "source": "heading"}
                elif cur is None or cur["confidence"] < self.threshold:
                    out[k] = {"type": "Other", "confidence": cur["confidence"] if cur else 0.0, "source": "low_confidence"}
        return out
